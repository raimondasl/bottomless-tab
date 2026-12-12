"""Group `texts` of the independent re-derivation: figures the paper quotes from four hand-written texts.

Written blind from its sheet, ``docs/rederive/texts.md`` (sections 3-5 and the contract of section 8). The program goes
one step upstream of each hand-written line: it recomputes figures that restate a committed or raw record (the oracle
audit's records, the spot check, the G0 red-team run, D6's diagnostic units, the real-data loop sample, the G1 pilot
loops, the G3 re-derivation's report, the ``g3`` group's re-derived H3 points), recomputes three closed forms (the V'
flag's power at the MDD, the clip's bound, D6's one-sided McNemar p) and, for constants an earlier approved text
states, reads that text by pattern (sheet 4A.1).

    uv run python -m analysis.rederive.texts --out DIR [--part n100|h285|all] [--repo-root .]
        [--raw-root results/raw] [--loops-out DIR_L] [--g3-out DIR_G]
        [--g3-report results/raw/g3-rederive/g3-confirmatory/report.json] [--rerun-oracle-tests] [--self-test]

Outputs ``DIR/values.json`` and ``DIR/meta.json`` (and ``DIR/rerun/pytest_stdout.txt`` with --rerun-oracle-tests).
The console prints counts, paths and sha256s only. Exit 0 when every token of the part has a value, 2 when any is not
computed, 3 on any other error. No resampling (sheet section 6): ``values.json`` carries no ``seed_scheme`` or ``se``.
Single-threaded, standard library only, plus ``bottomless.risk`` (CLIP_EPS) and ``harness.diag`` (a cross-check).
"""

from __future__ import annotations

import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")
for _v in THREAD_VARS:
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import decimal  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

UNIT = "texts"
SHEET = "docs/rederive/texts.md"

# ---------------------------------------------------------------------------------------------------------------
# tokens (sheet section 5) and their formats (4A.5)
N100_TOKENS = [
    "C01.adv_err", "C02.max_diff", "C02.rows_m", "C01.cards", "C01.dp_bound", "C01.dp_obs", "C03.resolution",
    "S3.fulljoint_spread", "S3.gibbs_bound", "C04.n", "C04.pass", "C05.image", "C05.passed", "C05.probes",
    "C43.claim_pts", "C44.claim_pts", "C07.flag_power", "C36.pilot_mismatch", "C58.share_pct", "C72.sample_share",
    "D6.p_one", "PR.prior_k100_hi", "PR.prior_k100_lo", "S3.crit3_natural_fail", "S3.crit3_rate_max",
    "S3.crit3_rate_min",
]
H285_TOKENS = ["C43.gain_pts", "C44.gain_pts", "C85.export_trunc", "C91.agree", "C91.lines"]
FORMATS = {
    "C01.adv_err": "raw", "C02.max_diff": "raw", "C02.rows_m": "fixed:2", "C01.cards": "int", "C01.dp_bound": "raw",
    "C01.dp_obs": "raw", "C03.resolution": "raw", "S3.fulljoint_spread": "raw", "S3.gibbs_bound": "raw",
    "C04.n": "int", "C04.pass": "int", "C05.image": "raw", "C05.passed": "int", "C05.probes": "int",
    "C43.claim_pts": "int", "C43.gain_pts": "signed:1", "C44.claim_pts": "int", "C44.gain_pts": "fixed:1",
    "C85.export_trunc": "raw", "C91.agree": "raw", "C91.lines": "int", "C07.flag_power": "int",
    "C36.pilot_mismatch": "int", "C58.share_pct": "int", "C72.sample_share": "raw", "D6.p_one": "raw",
    "PR.prior_k100_hi": "raw", "PR.prior_k100_lo": "raw", "S3.crit3_natural_fail": "int",
    "S3.crit3_rate_max": "fixed:3", "S3.crit3_rate_min": "fixed:3",
}
T_TOKENS = {"C01.adv_err", "C02.max_diff", "C01.dp_bound", "C01.dp_obs", "C03.resolution", "S3.fulljoint_spread",
            "C05.image", "C43.claim_pts", "C44.claim_pts", "C58.share_pct", "PR.prior_k100_hi", "PR.prior_k100_lo"}

# ---------------------------------------------------------------------------------------------------------------
# inputs (sheet 3B-3F); repository-relative, forward slashes
PREREG = "PREREG.md"
PLAN = "PLAN.md"
IFACE = "docs/g3-interface.md"
PREMISE = "docs/premise-check.md"
AUDIT_README = "analysis/oracle_audit/README.md"
INV20 = "analysis/oracle_audit/hardening/round2/verify-b/invariance/results_20k.jsonl"
INV100 = "analysis/oracle_audit/hardening/round2/verify-b/invariance/results_100k.jsonl"
REPRO = "analysis/oracle_audit/hardening/round2/verify-b/adversarial/new/out_summary_repro.txt"
TRANSCRIPT = "analysis/oracle_audit/hardening/round1/review/pytest_s_out.txt"
POWER009 = "analysis/oracle_audit/evidence/power_pool-009.json"
POWER000 = "analysis/oracle_audit/verify/evidence/v3_power_pool-000.json"
TEST_ADMITTED = "tests/test_oracle_admitted.py"
RISK = "bottomless/risk.py"
SPOT_META = "results/spotcheck/m2-spotcheck/meta.json"
SPOT_SUMMARY = "results/spotcheck/m2-spotcheck/summary.md"
RT_META = "results/redteam/redteam-20261004/meta.json"
RT_REPORT = "results/redteam/redteam-20261004/report.json"
UNITS = "results/diag/diag-20261021b/units.jsonl"
SAMPLE = "results/loop-sample/m3-real-greedy-20261117/sample.json"
REAL_CONFIG = "harness/configs/m3-real-greedy.json"
RUNLIST = "results/g3-runlist/g3-runlist-20261127/runlist.json"
REAL_EVAL = "results/g3-runlist/g3-real-eval-20261127/real_eval.json"
INSTANCES = "instances"
G3_REPORT_KEY = "g3-report"  # the 285H report.json's pin key (its path is an option)

PINS = {
    PREREG: "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d",
    PLAN: "d1da8af15e55b4ddc3cc3a5ffc603699995a7493765a226c541c3d525854c46f",
    IFACE: "cdb28369461a0d86efcf2a584a485c4b67998a7da468e4f9390c757aa8bc6974",
    PREMISE: "f1fa51aa59dc78fab85f4db389448b1bf0dd7cf147c957ce64a80f3c475c65e4",
    AUDIT_README: "a33780552f9a03dbb2594b4b2b85909e8a47447eb0d1e88a286f3bc076414637",
    INV20: "6bdc615833cc9c9c6f5a3b224d0cfc5e58dfa4430b42deed34e6f0e0fb14e268",
    INV100: "253322c97a22d73fb880eafc15b71a099a144cfd10babaa3fcb091d107b40c7d",
    REPRO: "65cf1eca0e4022d30e1a62f69e1a737954f5504e2bb06a4bed8ca67b35b4dc06",
    TRANSCRIPT: "2cedef637441af0633066606f067d987e4f6a912c4542bded0afc551b10b103a",
    POWER009: "442d0ddc58a7f461a083eeed32004e207910b3ea0109777b98e5de4a96f50519",
    POWER000: "82ca4c8cc8329c340c7d4db5be0b65342c15cf96fb8ea6b54c2df11f311f81a9",
    TEST_ADMITTED: "d3e9ae50cddbdefd9d585ebfa48b5d8545688511d51d5ddd54c95a72d7c19e74",
    RISK: "2ce18c24688253f941f49370324de21acc1ec36d96e05d5ba0a5f57babb5fdfb",
    SPOT_META: "88df63c7454248f6618e985078d3bc9676249de859dc2d14501600f660aa5111",
    SPOT_SUMMARY: "5f0916b974558665dc651843da84264442e0979d03a1b52ef3753f9365eb55ab",
    RT_META: "a13b6b0687329c19fd99b200629dfb14ebc62ccb7a855e0c8869d628793efab1",
    RT_REPORT: "593c66ad6b76f9827a8bd4769bb281123e23b79c9bee8fab0c0e3f18270b8a83",
    UNITS: "6312d6fc51ac836e8b4d086d8a05fb2c9f9395bafb9aeb11ca95b85af494d863",
    SAMPLE: "da0511f9b265ed88fd4ade113df0d3b9bfaaf2b1528ddb6f00daf1fbd0117f00",
    REAL_CONFIG: "e58f44bd2c70971a444a32984978a0c7a7685f9d162824a2338c157a3c320fa9",
    RUNLIST: "2ac47b1f5860922ecd9fb8a373dd4e46dff48bcf0f720754918b52da162e48db",
    REAL_EVAL: "20f2a8d6bad7dbb310c80690178c96627271b3b7dd3694379af1fcda54e1c3bf",
    G3_REPORT_KEY: "2906a7bfa6f17ee7f2a9075642a71c606a5d699f6b355ed02dd354c3f6282f7d",
}

# the regular expressions the sheet names
RX_ASSERT_BOUND = r"^\s*assert dP <= (\S+)\s*$"                                       # 4E
RX_CARD_GUARD = r"assert len\(CARDS\) == ([0-9]+)"                                    # 4D
RX_DP_LINE = r"^\s*(pool-[0-9]+): max\|dP\| ([0-9.]+e[-+][0-9]+), oracle err max "    # 4E
RX_FJ_LINE = r"^\s*(\S+): max spread of \(full joint - blanket\) over z: ([0-9.]+e[-+][0-9]+)\s*$"  # 4F
RX_SILENT_DP = r"\|dP\|=([0-9.]+e[-+][0-9]+)"                                         # 4C
RX_RESOLUTION = r"resolve errors of about (\S+) nats"                                 # 4G
RX_C43 = r"by more than ([0-9]+) pp in false-promotion rate"                         # 4K
RX_C44 = r"beats it by at least ([0-9]+) pp"                                          # 4K
RX_IFACE_75 = r"the claim at_most\(([0-9.]+)\)"                                       # 4K
RX_IFACE_74 = r"\*\*Claim:\*\* at_least\(([0-9.]+)\)"                                 # 4K
RX_FLAG_T = r"\|mean / SE\| > ([0-9.]+)"                                              # 4O
RX_MDD = "the MDD is ([0-9.]+) × SE"                                             # 4O
RX_MEDIANS = "median sd_dV/σ0 of ([0-9.]+) against luna's ([0-9.]+)"            # 4P
RX_F0_SHARE = r"F0 \(no validation feedback\) reaches at least ([0-9]+)% of F1"      # 4Q
RX_F0_PREREG = "for F0 minus ([0-9.]+) ×"                                        # 4Q
RX_F0_IFACE = r"tgain\(a\) . ([0-9.]+)" + "·" + r"tgain\(b\)"                    # 4Q
RX_SEED = r"seed string `([^`]*)`"                                                    # 4R
RX_TWO_SIDED = r"two-sided, p = ([0-9.]+)"                                            # 4S
RX_PRIOR = r"null-ratchet simulation gives ([0-9.]+)-([0-9.]+) SU at K = 100"        # 4T
RX_PRIOR_PREMISE = r"null-ratchet ([0-9.]+)-([0-9.]+) SU"                             # 4T
RX_CRIT3 = r"rates from [0-9.]+ \((pool-[0-9]+)\) to [0-9.]+ \((pool-[0-9]+)\)"       # 4U

PILOT_CELLS = {(i, d) for i in ("pool-000", "pool-003", "pool-007", "pool-029") for d in (0, 1)}
REPORT_FORMAT = "bottomless-g3-rederive-report-v1"


class Refuse(Exception):
    """A token (or a group of tokens) is not computed; ``cls`` is the reason class printed on stderr."""

    def __init__(self, cls: str, detail: str = ""):
        super().__init__(cls)
        self.cls = cls
        self.detail = detail

    def reason(self) -> str:
        return f"{self.cls}: {self.detail}" if self.detail else self.cls


# ---------------------------------------------------------------------------------------------------------------
# small helpers

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_lines(text: str) -> list[str]:
    """Split on LF, drop one trailing CR per line; a final LF does not start another line (4A.1)."""
    parts = text.split("\n")
    if text.endswith("\n"):
        parts = parts[:-1]
    return [p[:-1] if p.endswith("\r") else p for p in parts]


def jsonl_strict(data: bytes, label: str) -> list[dict]:
    """A committed JSONL file: every non-blank line must be a JSON object."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise Refuse("input-damaged", f"{label} is not UTF-8") from None
    out = []
    for i, line in enumerate(split_lines(text), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            raise Refuse("input-damaged", f"{label}: line {i} is not JSON") from None
        if not isinstance(rec, dict):
            raise Refuse("input-damaged", f"{label}: line {i} is not a JSON object")
        out.append(rec)
    return out


def jsonl_records(data: bytes, label: str) -> tuple[list[dict], bool]:
    """Raw records (harness/records.py:308-323): complete lines only; a torn last line (no final LF) is ignored; a
    damaged complete line refuses."""
    end = data.rfind(b"\n") + 1
    torn = len(data) > end
    out = []
    for i, line in enumerate(data[:end].split(b"\n")[:-1], 1):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refuse("input-damaged", f"{label}: line {i} is damaged") from None
        if not isinstance(rec, dict):
            raise Refuse("input-damaged", f"{label}: line {i} is not a JSON object")
        out.append(rec)
    return out, torn


def json_object(data: bytes, label: str, dup_check: bool = False) -> dict:
    def hook(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise Refuse("refused", f"{label} repeats a key")
        return dict(pairs)
    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=hook if dup_check else None)
    except (UnicodeDecodeError, ValueError):
        raise Refuse("input-damaged", f"{label} is not JSON") from None
    if not isinstance(obj, dict):
        raise Refuse("input-damaged", f"{label} is not a JSON object")
    return obj


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def finite_num(x) -> bool:
    return is_num(x) and math.isfinite(float(x))


def num_text(s: str) -> Decimal:
    """A figure captured from a text, as an exact decimal; a trailing full stop (sentence punctuation) is dropped."""
    t = s.rstrip(".")
    try:
        d = Decimal(t)
    except decimal.InvalidOperation:
        raise Refuse("pattern", "captured figure is not a number") from None
    if not d.is_finite():
        raise Refuse("pattern", "captured figure is not finite")
    return d


def sci(s: str) -> Decimal:
    """A number written <mantissa>e<exponent>, parsed exactly (4A.2)."""
    try:
        d = Decimal(s)
    except decimal.InvalidOperation:
        raise Refuse("input-damaged", "a scientific number does not parse") from None
    if not d.is_finite():
        raise Refuse("input-damaged", "a scientific number is not finite")
    return d


# ---------------------------------------------------------------------------------------------------------------
# rounding forms (4A.3, 4A.4)

def exp_text(e: int) -> str:
    """4A.3: e, a minus sign for a negative exponent, then the digits without leading zeros."""
    return f"e{e}" if e >= 0 else f"e-{-e}"


def normalise(d: Decimal) -> tuple[Decimal, int]:
    """d = m x 10^e with 1 <= m < 10, exactly (no context rounding)."""
    if not d.is_finite() or d <= 0:
        raise ValueError("normalise needs a positive finite number")
    _, digits, _ = d.as_tuple()
    e = d.adjusted()
    m = Decimal((0, digits, -(len(digits) - 1)))
    return m, e


def f2(x: float) -> str:
    """F2: two significant figures, format(x, '.1e') on the double, exponent respelled."""
    s = format(x, ".1e")
    mant, ex = s.split("e")
    return mant + exp_text(int(ex))


def _one_figure(d: Decimal, rounding: str) -> str:
    m, e = normalise(d)
    k = int(m.to_integral_value(rounding=rounding))
    if k == 10:
        k, e = 1, e + 1
    return f"{k}{exp_text(e)}"


def u1(d: Decimal) -> str:
    """U1: round up to one significant figure (ceiling of the normalised mantissa)."""
    return _one_figure(d, ROUND_CEILING)


def n1(d: Decimal) -> str:
    """N1: one significant figure, round half up (cross-check only)."""
    return _one_figure(d, ROUND_HALF_UP)


def dec_of(x) -> str:
    """DEC: 1e<exponent of the normalised form>; a float goes through Decimal(repr(x))."""
    d = x if isinstance(x, Decimal) else Decimal(repr(float(x)))
    if not d.is_finite() or d == 0:
        raise ValueError("DEC needs a non-zero finite number")
    return f"1{exp_text(d.adjusted())}"


def s1(r: float) -> int:
    """S1: one significant figure, round half up, for r >= 1, as an integer."""
    d = Decimal(repr(float(r)))
    if not d.is_finite() or d < 1:
        raise ValueError("S1 needs r >= 1")
    m, e = normalise(d)
    k = int(m.to_integral_value(rounding=ROUND_HALF_UP))
    if k == 10:
        k, e = 1, e + 1
    return k * 10 ** e


def p3(p: Fraction) -> str:
    """P3: an exact fraction in [0, 1], round half up to three decimals, written 0.ddd (1.000 at one)."""
    if p < 0 or p > 1:
        raise ValueError("P3 needs p in [0, 1]")
    k = math.floor(p * 1000 + Fraction(1, 2))
    return f"{k // 1000}.{k % 1000:03d}"


def tp(x: Decimal) -> str:
    """TP: m x 10^e with the multiplication sign U+00D7 and, for a negative e, the minus sign U+2212."""
    m, e = normalise(x)
    _, digits, _ = m.as_tuple()
    digits = tuple(digits)
    while len(digits) > 1 and digits[-1] == 0:
        digits = digits[:-1]
    mtext = format(Decimal((0, digits, -(len(digits) - 1))), "f")
    return f"{mtext} × 10^{chr(0x2212) if e < 0 else ''}{abs(e)}"


def same_figure(a: str, b: str) -> bool:
    """Two printed figures agree when the strings are equal or both parse to the same exact decimal."""
    if a == b:
        return True
    try:
        return Decimal(a.rstrip(".")) == Decimal(b.rstrip("."))
    except decimal.InvalidOperation:
        return False


# ---------------------------------------------------------------------------------------------------------------
# the run's state

class Run:
    def __init__(self, repo, part: str, raw_root=None, loops_out=None, g3_out=None, g3_report=None, pins=None):
        self.repo = Path(repo).resolve()
        self.part = part
        self.raw_root = Path(raw_root).resolve() if raw_root else self.repo / "results" / "raw"
        self.loops_out = Path(loops_out).resolve() if loops_out else None
        self.g3_out = Path(g3_out).resolve() if g3_out else None
        self.g3_report = (Path(g3_report).resolve() if g3_report
                          else self.raw_root / "g3-rederive" / "g3-confirmatory" / "report.json")
        self.pins = dict(PINS) if pins is None else dict(pins)
        toks = {"n100": N100_TOKENS, "h285": H285_TOKENS, "all": N100_TOKENS + H285_TOKENS}[part]
        self.part_tokens = list(toks)
        self.inputs: dict[str, dict] = {}
        self.reads: list[dict] = []
        self.checks: dict[str, str] = {}
        self.check_details: dict[str, str] = {}
        self.counts: dict[str, object] = {}
        self.extra: dict[str, object] = {}
        self.notes: dict[str, list[str]] = {}
        self.values: dict[str, object] = {}
        self.not_computed: dict[str, str] = {}
        self.reason_class: dict[str, str] = {}
        self._bytes: dict[str, bytes] = {}
        self._lines: dict[str, list[str]] = {}
        self._cards = None
        self._loop_lines = None

    # -- files
    def resolve(self, p) -> Path:
        p = Path(p)
        return p if p.is_absolute() else self.repo / p

    def show(self, p) -> str:
        p = self.resolve(p).resolve()
        try:
            return p.relative_to(self.repo).as_posix()
        except ValueError:
            return p.as_posix()

    def load(self, p, pin_key: str | None = None) -> bytes:
        key = self.show(p)
        if key in self._bytes:
            return self._bytes[key]
        try:
            data = self.resolve(p).read_bytes()
        except OSError:
            raise Refuse("input-missing", key) from None
        sha = sha256_bytes(data)
        pk = pin_key or key
        pin = self.pins.get(pk)
        self.inputs[key] = {"path": key, "sha256": sha, "pin_expected": pin,
                            "pin_match": None if pin is None else sha == pin}
        self._bytes[key] = data
        return data

    def pin_match(self, p) -> bool | None:
        return self.inputs[self.show(p)]["pin_match"]

    def require_pin(self, p, toks) -> None:
        """Committed and raw records: a pin mismatch puts the tokens that read the file in not_computed."""
        if self.pin_match(p) is False:
            for t in toks:
                self.refuse(t, Refuse("pin", self.show(p)))

    def text_lines(self, p) -> list[str]:
        key = self.show(p)
        if key not in self._lines:
            data = self.load(p)
            try:
                self._lines[key] = split_lines(data.decode("utf-8"))
            except UnicodeDecodeError:
                raise Refuse("input-damaged", f"{key} is not UTF-8") from None
        return self._lines[key]

    # -- tokens, notes, checks
    def put(self, tok: str, value) -> None:
        if tok in self.not_computed or tok not in self.part_tokens:
            return
        self.values[tok] = value

    def refuse(self, tok: str, exc: Refuse) -> None:
        if tok in self.not_computed or tok not in self.part_tokens:
            return
        self.values.pop(tok, None)
        self.not_computed[tok] = exc.reason()
        self.reason_class[tok] = exc.cls

    def note(self, tok: str, text: str) -> None:
        if tok in self.part_tokens:
            self.notes.setdefault(tok, []).append(text)

    def check(self, name: str, ok: bool, toks=(), detail: str | None = None) -> None:
        self.checks[name] = "yes" if ok else "no"
        if detail:
            self.check_details[name] = detail
        if not ok:
            for t in toks:
                self.note(t, f"cross-check {name}: no" + (f" ({detail})" if detail else ""))

    def xcheck(self, name: str, toks, fn) -> None:
        try:
            ok = bool(fn())
        except Refuse as e:
            self.check(name, False, toks, detail=e.reason())
            return
        self.check(name, ok, toks)

    def not_run(self, name: str, why: str) -> None:
        self.checks[name] = "not run"
        self.check_details[name] = why

    def group(self, toks, fn) -> None:
        toks = [t for t in toks if t in self.part_tokens]
        if not toks:
            return
        try:
            fn(self)
        except Refuse as e:
            for t in toks:
                if t not in self.values:
                    self.refuse(t, e)

    # -- shared inputs
    def cards(self) -> dict:
        """instances/*.json (not recursive): stem -> parsed object (None when it does not parse)."""
        if self._cards is None:
            d = self.resolve(INSTANCES)
            if not d.is_dir():
                raise Refuse("input-missing", INSTANCES)
            files = sorted(p for p in d.iterdir() if p.is_file() and p.name.endswith(".json"))
            cards = {}
            for p in files:
                data = self.load(p)
                try:
                    obj = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    obj = None
                cards[p.name[:-len(".json")]] = obj
            self._cards = cards
        return self._cards

    def stems(self) -> set:
        return set(self.cards())

    def loop_lines(self) -> tuple[list[dict], dict]:
        """The loop reader's loops.jsonl and runs.jsonl (docs/rederive/loops.md section 8)."""
        if self._loop_lines is None:
            if self.loops_out is None:
                raise Refuse("input-missing", "--loops-out not given")
            lines = jsonl_strict(self.load(self.loops_out / "loops.jsonl"), "loops.jsonl")
            runs = {}
            for r in jsonl_strict(self.load(self.loops_out / "runs.jsonl"), "runs.jsonl"):
                runs[r.get("run_id")] = r
            self._loop_lines = (lines, runs)
        return self._loop_lines


# ---------------------------------------------------------------------------------------------------------------
# 4A.1: reading a line of a text

def section_range(lines: list[str], heading: str) -> range:
    starts = [i for i, ln in enumerate(lines) if ln.startswith(heading)]
    if len(starts) != 1:
        raise Refuse("pattern", f"section heading '{heading.strip()}' found {len(starts)} times")
    s = starts[0]
    e = next((j for j in range(s + 1, len(lines)) if lines[j].startswith("## ") or lines[j].startswith("### ")),
             len(lines))
    return range(s, e)


def read_text(R: Run, rel: str, regex: str, hint=None, mode: str = "hint", section: str | None = None,
              purpose: str = "") -> tuple[tuple, int]:
    """4A.1. mode 'hint': on the pinned bytes take the hint line (exactly one match), else search every line (exactly
    one line must match). mode 'search' (the sheet's "(search)" reads): always search. A section read searches only
    the section's lines. Returns (groups, line number)."""
    R.load(rel)
    lines = R.text_lines(rel)
    pinned = R.pin_match(rel) is True
    rx = re.compile(regex)
    entry = {"purpose": purpose, "path": rel, "sha256": R.inputs[rel]["sha256"], "pin_match": pinned,
             "mode": "section" if section else mode, "hint": hint, "section": section.strip() if section else None,
             "line_used": None, "outcome": None}
    R.reads.append(entry)
    if section is None and mode == "hint" and pinned:
        line = lines[hint - 1] if 1 <= hint <= len(lines) else None
        k = len(rx.findall(line)) if line is not None else 0
        if k != 1:
            entry["outcome"] = f"pattern on the pinned line {k} times"
            raise Refuse("pattern", f"pattern not on the pinned line ({rel}:{hint})")
        entry["line_used"] = hint
        entry["outcome"] = "ok"
        return rx.search(line).groups(), hint
    rng = section_range(lines, section) if section else range(len(lines))
    hits = [i for i in rng if rx.search(lines[i])]
    if len(hits) != 1:
        entry["outcome"] = f"pattern found {len(hits)} times"
        if pinned:
            raise Refuse("pattern", f"pattern found {len(hits)} times ({rel})")
        raise Refuse("text-changed", f"text changed, pattern found {len(hits)} times ({rel})")
    i = hits[0]
    entry["line_used"] = i + 1
    entry["outcome"] = "ok"
    return rx.search(lines[i]).groups(), i + 1


def json_key_line(R: Run, rel: str, key: str) -> int | None:
    """The line of a JSON file holding a key (for a T token's source note); None unless exactly one."""
    hits = [i + 1 for i, ln in enumerate(R.text_lines(rel)) if f'"{key}"' in ln]
    return hits[0] if len(hits) == 1 else None


# ---------------------------------------------------------------------------------------------------------------
# 4B: the oracle's invariance after the audit

INV_FIELDS = ("card", "n", "path", "max_abs_d_r0", "max_abs_d_r1", "bit_identical_r1", "card_hash_ok",
              "oracle_sha_start", "oracle_sha_end")


def invariance_validate(recs: list[tuple[str, int, dict]]) -> None:
    seen = set()
    for _, _, r in recs:
        for k in INV_FIELDS:
            if k not in r:
                raise Refuse("refused", f"an invariance record lacks {k}")
        if not isinstance(r["card"], str) or not is_int(r["n"]) or not isinstance(r["path"], str):
            raise Refuse("input-damaged", "an invariance record has a mistyped card, n or path")
        if r["max_abs_d_r0"] is not None and not finite_num(r["max_abs_d_r0"]):
            raise Refuse("input-damaged", "an invariance record has a mistyped max_abs_d_r0")
        key = (r["card"], r["n"], r["path"])
        if key in seen:
            raise Refuse("refused", "a repeated (card, n, path) in the invariance records")
        seen.add(key)


def g_invariance(R: Run) -> None:
    T1, T2 = "C02.max_diff", "C02.rows_m"
    recs = []
    for rel in (INV20, INV100):
        data = R.load(rel)
        R.require_pin(rel, [T1, T2])
        recs += [(rel, i, r) for i, r in enumerate(jsonl_strict(data, rel), 1)]
    invariance_validate(recs)
    R.counts["4B.records"] = len(recs)
    nulls = sum(r["max_abs_d_r0"] is None for _, _, r in recs)
    R.counts["4B.max_abs_d_r0_nulls"] = nulls
    nonnull = [(float(r["max_abs_d_r0"]), rel, i, r) for rel, i, r in recs if r["max_abs_d_r0"] is not None]
    # C02.max_diff
    if not nonnull:
        R.refuse(T1, Refuse("refused", "every max_abs_d_r0 is null"))
    else:
        top = max(nonnull, key=lambda t: t[0])
        R.put(T1, f2(top[0]))
        R.note(T1, f"source {top[1]} record {top[2]}")
        cls = [v for v, _, _, r in nonnull if r["path"] == "class"]
        R.xcheck("4B.class_max_equals_value", [T1], lambda: bool(cls) and f2(max(cls)) == f2(top[0]))
    # C02.rows_m
    sums: dict[str, int] = {}
    for _, _, r in recs:
        sums[r["path"]] = sums.get(r["path"], 0) + r["n"]
    if set(sums) != {"class", "pit"}:
        R.refuse(T2, Refuse("refused", "the paths are not exactly class and pit"))
    elif sums["class"] != sums["pit"]:
        R.refuse(T2, Refuse("refused", "the two paths' row sums differ"))
    else:
        R.put(T2, sums["class"] / 10 ** 6)

    # cross-checks
    def cards_ok():
        stems = R.stems()
        cards = {r["card"] for _, _, r in recs}
        if cards != stems:
            return False
        for c in cards:
            ns = {p: sorted(r["n"] for _, _, r in recs if r["card"] == c and r["path"] == p) for p in ("class", "pit")}
            if ns["class"] != ns["pit"]:
                return False
        return True
    R.xcheck("4B.cards_and_sizes", [T1, T2], cards_ok)
    R.xcheck("4B.bit_identical_r1", [T1], lambda: all(
        r["bit_identical_r1"] is True and is_num(r["max_abs_d_r1"]) and r["max_abs_d_r1"] == 0 for _, _, r in recs))
    R.xcheck("4B.card_hash_and_oracle_sha", [T1, T2], lambda: all(r["card_hash_ok"] is True for _, _, r in recs)
             and len({r["oracle_sha_start"] for _, _, r in recs} | {r["oracle_sha_end"] for _, _, r in recs}) == 1)


# ---------------------------------------------------------------------------------------------------------------
# 4C: the adversarial cards' silent errors

def silent_errors(lines: list[str]) -> tuple[list[tuple[Decimal, int]], dict]:
    out = []
    stats = {"silent_lines": 0, "raised_lines": 0, "accepts_without_dp": 0, "accepts_and_raised": 0}
    for i, ln in enumerate(lines, 1):
        if ln.startswith("#"):
            continue
        accepts = re.search(r"\bACCEPTS\b", ln) is not None
        if "RAISED" in ln:
            stats["raised_lines"] += 1
            if accepts:
                stats["accepts_and_raised"] += 1
            continue
        if not accepts:
            continue
        ms = re.findall(RX_SILENT_DP, ln)
        if not ms:
            stats["accepts_without_dp"] += 1
            continue
        stats["silent_lines"] += 1
        out += [(sci(m), i) for m in ms]
    return out, stats


def g_adv(R: Run) -> None:
    T = "C01.adv_err"
    R.load(REPRO)
    R.require_pin(REPRO, [T])
    found, stats = silent_errors(R.text_lines(REPRO))
    for k, v in stats.items():
        R.counts[f"4C.{k}"] = v
    if not found:
        raise Refuse("refused", "no silent-error line")
    top = max(found, key=lambda t: t[0])
    if top[0] <= 0:
        raise Refuse("refused", "the largest silent error is not positive")
    R.put(T, dec_of(top[0]))
    R.note(T, f"source {REPRO}:{top[1]}")


# ---------------------------------------------------------------------------------------------------------------
# 4D: the admitted cards

def g_cards(R: Run) -> None:
    T = "C01.cards"
    cards = R.cards()
    bad = [s for s, o in cards.items() if not isinstance(o, dict) or o.get("instance_id") != s]
    R.counts["4D.cards_not_matching_stem"] = len(bad)
    if bad:
        raise Refuse("refused", "a card does not parse or its instance_id differs from its file stem")
    R.put(T, len(cards))

    def guard():
        (g,), _ = read_text(R, TEST_ADMITTED, RX_CARD_GUARD, hint=65, purpose="4D cross-check")
        return int(g) == len(cards)
    R.xcheck("4D.test_card_guard", [T], guard)

    def hashes():
        for o in cards.values():
            a = (o.get("meta") or {}).get("admission") if isinstance(o.get("meta"), dict) else None
            if not isinstance(a, dict) or not isinstance(a.get("card_hash"), str):
                return False
        return True
    R.xcheck("4D.every_card_has_hash", [T], hashes)


# ---------------------------------------------------------------------------------------------------------------
# 4E, 4F: the oracle tests' transcript

def transcript_dp(lines: list[str]) -> tuple[dict, dict]:
    """Admitted-card lines: card -> (Decimal, line); a repeated card is refused."""
    out = {}
    for i, ln in enumerate(lines, 1):
        m = re.search(RX_DP_LINE, ln)
        if m:
            if m.group(1) in out:
                raise Refuse("refused", "a card appears twice among the admitted-card lines")
            out[m.group(1)] = (sci(m.group(2)), i)
    return out, {"dp_lines": len(out)}


def transcript_fj(lines: list[str]) -> dict:
    out = {}
    for i, ln in enumerate(lines, 1):
        m = re.search(RX_FJ_LINE, ln)
        if m:
            if m.group(1) in out:
                raise Refuse("refused", "a name appears twice among the full-joint lines")
            out[m.group(1)] = (sci(m.group(2)), i)
    return out


def dp_obs_value(found: dict, stems: set) -> tuple[Decimal, int]:
    if set(found) != stems:
        raise Refuse("refused", "the admitted-card lines' cards differ from instances/")
    top = max(found.values(), key=lambda t: t[0])
    if top[0] <= 0:
        raise Refuse("refused", "the largest |dP| is not positive")
    return top


def g_dp_bound(R: Run) -> None:
    T = "C01.dp_bound"
    (lit,), line = read_text(R, TEST_ADMITTED, RX_ASSERT_BOUND, hint=60, purpose=T)
    k = sum(1 for ln in R.text_lines(TEST_ADMITTED) if re.search(RX_ASSERT_BOUND, ln))
    R.counts["4E.assert_lines"] = k
    if k != 1:
        raise Refuse("pattern", f"the assertion pattern matches {k} lines of {TEST_ADMITTED}")
    R.put(T, lit)
    R.note(T, f"source {TEST_ADMITTED}:{line}")


def g_dp_obs(R: Run) -> None:
    T = "C01.dp_obs"
    R.load(TRANSCRIPT)
    R.require_pin(TRANSCRIPT, [T])
    found, _ = transcript_dp(R.text_lines(TRANSCRIPT))
    R.counts["4E.admitted_card_lines"] = len(found)
    M, line = dp_obs_value(found, R.stems())
    R.put(T, u1(M))
    R.note(T, f"source {TRANSCRIPT}:{line}")
    R.check("4E.n1_equals_u1", n1(M) == u1(M), [T])


def g_fulljoint(R: Run) -> None:
    T = "S3.fulljoint_spread"
    R.load(TRANSCRIPT)
    R.require_pin(TRANSCRIPT, [T])
    found = transcript_fj(R.text_lines(TRANSCRIPT))
    R.counts["4F.full_joint_lines"] = len(found)
    if not found:
        raise Refuse("refused", "no full-joint line")
    M, line = max(found.values(), key=lambda t: t[0])
    if M <= 0:
        raise Refuse("refused", "the largest spread is not positive")
    R.put(T, u1(M))
    R.note(T, f"source {TRANSCRIPT}:{line}")
    R.check("4F.names_include_listed_cards", {"pool-007", "pool-009", "pool-035"} <= set(found), [T])
    R.check("4F.n1_equals_u1", n1(M) == u1(M), [T])


# ---------------------------------------------------------------------------------------------------------------
# 4G: the sampled-label checks' resolution

def g_resolution(R: Run) -> None:
    T = "C03.resolution"
    (cap,), line = read_text(R, AUDIT_README, RX_RESOLUTION, hint=499, purpose=T)
    R.put(T, cap)
    R.note(T, f"source {AUDIT_README}:{line}")

    def p009():
        o = json_object(R.load(POWER009), POWER009)
        if R.pin_match(POWER009) is False:
            raise Refuse("pin", POWER009)
        v = o["child_sd_x1.1"]["T_error_for_bayes_predictor"]
        return finite_num(v) and v != 0 and same_figure(dec_of(v), cap)

    def p000():
        txt = R.load(POWER000).decode("utf-8")
        if R.pin_match(POWER000) is False:
            raise Refuse("pin", POWER000)
        o, _ = json.JSONDecoder().raw_decode(txt)
        x = o["child_sd_x1.10"]
        return x, finite_num(x["T_err_bayes"]) and x["T_err_bayes"] != 0 and same_figure(dec_of(x["T_err_bayes"]), cap)

    R.xcheck("4G.power_pool-009_dec", [T], lambda: _guard(p009))
    R.xcheck("4G.v3_power_pool-000_dec", [T], lambda: _guard(lambda: p000()[1]))
    R.xcheck("4G.v3_power_pool-000_passes_all", [T], lambda: _guard(lambda: p000()[0]["passes_all"] is True))


def _guard(fn):
    """Run a cross-check body; a missing key or a mistyped field reads as a 'no'."""
    try:
        return fn()
    except (KeyError, TypeError, ValueError, AttributeError, UnicodeDecodeError):
        return False


# ---------------------------------------------------------------------------------------------------------------
# 4H: the clip's bound

def gibbs_bound(eps: Decimal) -> Decimal:
    with decimal.localcontext() as c:
        c.prec = 60
        return eps * eps / 4


def gibbs_gain_check(eps: Decimal, x: Decimal) -> tuple[bool, int]:
    """The largest gain of the best clipped prediction over the oracle's own clipped one, on the grid p = eps j/1000,
    in decimal at precision 50; True when |G / x - 1| <= 1e-3."""
    with decimal.localcontext() as c:
        c.prec = 50
        one = Decimal(1)
        pmax = eps / (one + eps)
        qs0, qs1 = eps / (one + eps), one / (one + eps)
        best = None
        kept = 0
        for j in range(1, 1000):
            p = eps * j / 1000
            if p > pmax:
                continue
            kept += 1
            d = one - p + eps
            q0, q1 = eps / d, (one - p) / d
            lq = -p * q0.ln() - (one - p) * q1.ln()
            ls = -p * qs0.ln() - (one - p) * qs1.ln()
            g = lq - ls
            if best is None or g > best:
                best = g
        if best is None:
            return False, 0
        return abs(best / x - one) <= Decimal("1e-3"), kept


def g_gibbs(R: Run) -> None:
    T = "S3.gibbs_bound"
    R.load(RISK)
    R.require_pin(RISK, [T])
    try:
        import bottomless.risk as risk  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001 - an import failure leaves the token not computed
        raise Refuse("import", f"bottomless.risk ({type(e).__name__})") from None
    R.extra["4H.risk_module_file_is_repo_file"] = Path(risk.__file__).resolve() == R.resolve(RISK).resolve()
    eps_f = risk.CLIP_EPS
    if not finite_num(eps_f) or eps_f <= 0:
        raise Refuse("refused", "CLIP_EPS is not a positive number")
    E = Decimal(repr(float(eps_f)))
    x = gibbs_bound(E)
    R.put(T, tp(x))

    def binary():
        cards = R.cards()
        return bool(cards) and all(isinstance(o, dict) and is_int(o.get("n_classes")) and o["n_classes"] == 2
                                   for o in cards.values())
    R.xcheck("4H.every_card_binary", [T], binary)
    ok, kept = gibbs_gain_check(E, x)
    R.counts["4H.grid_points_kept"] = kept
    R.check("4H.numeric_gain_within_1e-3", ok, [T])


# ---------------------------------------------------------------------------------------------------------------
# 4I: the spot check

def spot_summary_pairs(lines: list[str]) -> list[tuple[str, str]]:
    starts = [i for i, ln in enumerate(lines) if ln.rstrip() == "## Result"]
    if len(starts) != 1:
        raise Refuse("refused", "summary.md has no single '## Result' heading")
    out = []
    for ln in lines[starts[0] + 1:]:
        if ln.startswith("#"):
            break
        m = re.match(r"^\s+(\S+): (\S+)\s*$", ln)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def spot_counts(meta: dict) -> tuple[int, int, list[dict]]:
    inst = meta.get("instances")
    if not isinstance(inst, list) or not all(isinstance(x, dict) for x in inst):
        raise Refuse("input-damaged", "the spot check's instances is not a list of objects")
    ids = [x.get("instance_id") for x in inst]
    if len(set(ids)) != len(ids):
        raise Refuse("refused", "a repeated instance_id in the spot check")
    return len(inst), sum(1 for x in inst if x.get("status") == "pass"), inst


def g_spot(R: Run) -> None:
    T1, T2 = "C04.n", "C04.pass"
    meta = json_object(R.load(SPOT_META), SPOT_META)
    R.require_pin(SPOT_META, [T1, T2])
    n, npass, inst = spot_counts(meta)
    R.put(T1, n)
    R.put(T2, npass)

    def summary():
        R.load(SPOT_SUMMARY)
        if R.pin_match(SPOT_SUMMARY) is False:
            raise Refuse("pin", SPOT_SUMMARY)
        pairs = spot_summary_pairs(R.text_lines(SPOT_SUMMARY))
        return sorted(pairs) == sorted((x.get("instance_id"), x.get("status")) for x in inst)
    R.xcheck("4I.summary_result_block", [T1, T2], summary)
    R.xcheck("4I.ids_are_cards", [T1, T2], lambda: {x.get("instance_id") for x in inst} == R.stems())

    def hashes():
        cards = R.cards()
        for x in inst:
            o = cards.get(x.get("instance_id"))
            try:
                if o["meta"]["admission"]["card_hash"] != x.get("card_hash"):
                    return False
            except (KeyError, TypeError):
                return False
        return True
    R.xcheck("4I.card_hashes", [T1, T2], hashes)
    R.check("4I.exit_completed", meta.get("exit_reason") == "completed", [T1, T2])


# ---------------------------------------------------------------------------------------------------------------
# 4J: the G0 red-team run

def redteam_counts(report: dict) -> tuple[int, int, int]:
    probes = [v for v in report.values() if isinstance(v, dict) and isinstance(v.get("passed"), bool)]
    return len(probes), sum(1 for v in probes if v["passed"]), len(report) - len(probes)


def g_redteam(R: Run) -> None:
    TP_, TPASS, TIMG = "C05.probes", "C05.passed", "C05.image"
    probes = passed = None
    try:
        report = json_object(R.load(RT_REPORT), RT_REPORT, dup_check=True)
        R.require_pin(RT_REPORT, [TP_, TPASS])
        probes, passed, other = redteam_counts(report)
        R.counts["4J.non_probe_entries"] = other
        R.put(TP_, probes)
        R.put(TPASS, passed)
    except Refuse as e:
        R.refuse(TP_, e)
        R.refuse(TPASS, e)
    meta = json_object(R.load(RT_META), RT_META)
    R.require_pin(RT_META, [TIMG])
    img = meta.get("image_id")
    m = re.match(r"sha256:([0-9a-f]{8})", img) if isinstance(img, str) else None
    if not m:
        R.refuse(TIMG, Refuse("refused", "image_id is not sha256: and eight lowercase hex characters"))
    else:
        R.put(TIMG, "sha256:" + m.group(1))
        ln = json_key_line(R, RT_META, "image_id")
        R.note(TIMG, f"source {RT_META}" + (f":{ln}" if ln else "") + " (image_id)")
    if probes is None:
        R.not_run("4J.meta_passed_iff_all_probes", "report refused")
    else:
        R.check("4J.meta_passed_iff_all_probes", meta.get("passed") is (passed == probes), [TP_, TPASS])
    R.check("4J.clean_tree", meta.get("git_dirty") is False, [TP_, TPASS, TIMG],
            None if "git_dirty" in meta else "git_dirty absent")
    R.check("4J.exit_completed", meta.get("exit_reason") == "completed", [TP_, TPASS, TIMG])


# ---------------------------------------------------------------------------------------------------------------
# 4K: H3's bounds

def g_claims(R: Run) -> None:
    T43, T44 = "C43.claim_pts", "C44.claim_pts"
    got = {}
    for tok, line, rx in ((T43, 101, RX_C43), (T44, 102, RX_C44)):
        try:
            (g,), used = read_text(R, PREREG, rx, hint=line, purpose=tok)
            got[tok] = int(g)
            R.put(tok, int(g))
            R.note(tok, f"source {PREREG}:{used}")
        except Refuse as e:
            R.refuse(tok, e)
    for tok, rx, name, hint in ((T43, RX_C43, "4K.plan_c43", 95), (T44, RX_C44, "4K.plan_c44", 96)):
        if tok not in got:
            R.not_run(name, "token not computed")
            continue
        R.xcheck(name, [tok], lambda rx=rx, tok=tok, name=name, hint=hint: int(
            read_text(R, PLAN, rx, hint=hint, mode="search", purpose=name)[0][0]) == got[tok])
    for tok, sec, rx, name in ((T43, "### 7.5 ", RX_IFACE_75, "4K.iface_7_5"),
                               (T44, "### 7.4 ", RX_IFACE_74, "4K.iface_7_4")):
        if tok not in got:
            R.not_run(name, "token not computed")
            continue
        R.xcheck(name, [tok], lambda sec=sec, rx=rx, tok=tok, name=name: num_text(
            read_text(R, IFACE, rx, section=sec, purpose=name)[0][0]) * 100 == Decimal(got[tok]))


# ---------------------------------------------------------------------------------------------------------------
# 4L: H3's gains in percentage points (part h285)

def g3_gain(vj: dict, key: str) -> float:
    nc = vj.get("not_computed") or {}
    vals = vj.get("values") or {}
    if not isinstance(nc, dict) or not isinstance(vals, dict):
        raise Refuse("input-damaged", "g3 values.json is malformed")
    if key in nc:
        raise Refuse("g3", f"{key} is in g3's not_computed")
    v = vals.get(key)
    if key not in vals or v is None or not finite_num(v):
        raise Refuse("g3", f"{key} is absent, null or not finite in g3's values")
    return 100 * float(v)


def g_gain(R: Run) -> None:
    if R.g3_out is None:
        raise Refuse("input-missing", "--g3-out not given")
    p = R.g3_out / "values.json"
    vj = json_object(R.load(p), R.show(p))
    R.check("4L.g3_unit", vj.get("unit") == "g3", ["C43.gain_pts", "C44.gain_pts"])
    for tok, key in (("C43.gain_pts", "C43.gain"), ("C44.gain_pts", "C44.gain")):
        try:
            R.put(tok, g3_gain(vj, key))
        except Refuse as e:
            R.refuse(tok, e)
            nc = vj.get("not_computed")
            if isinstance(nc, dict) and key in nc:
                R.note(tok, f"g3 reason: {nc[key]}")


# ---------------------------------------------------------------------------------------------------------------
# 4M: truncated loops among the export inputs (part h285)

def export_runs(runlist: dict, real_eval: dict) -> list[str]:
    try:
        a = runlist["b6"]["input_runs"]
        b = real_eval["input_runs"]
    except (KeyError, TypeError):
        raise Refuse("input-damaged", "input_runs missing") from None
    if not isinstance(a, list) or not isinstance(b, list) or not all(isinstance(x, str) for x in a + b):
        raise Refuse("input-damaged", "input_runs is not a list of run ids")
    out = []
    for r in a + b:
        if r not in out:
            out.append(r)
    return out


def export_trunc(runs: list[str], lines: list[dict], runs_meta: dict) -> tuple[str, dict, dict]:
    per_run, ids, complete = {}, {}, {}
    for r in runs:
        mine = [ln for ln in lines if ln.get("run_id") == r]
        rm = runs_meta.get(r) or {}
        by_count = len(mine) > 0 and len(mine) == rm.get("loops_started")
        complete[r] = {"lines_equal_loops_started": by_count, "not_started_empty": rm.get("not_started") == []}
        if not (by_count and rm.get("not_started") == []):
            raise Refuse("incomplete", "export input run incomplete in the loop reader's output")
        tr = [ln.get("loop_id") for ln in mine if ln.get("truncated") is True]
        per_run[r] = len(tr)
        ids[r] = tr
    hit = [r for r in runs if per_run[r] > 0]
    return (", ".join(hit) if hit else "none"), per_run, {"truncated_loop_ids": ids, "completeness": complete}


def g_export(R: Run) -> None:
    T = "C85.export_trunc"
    rl = json_object(R.load(RUNLIST), RUNLIST)
    re_ = json_object(R.load(REAL_EVAL), REAL_EVAL)
    R.require_pin(RUNLIST, [T])
    R.require_pin(REAL_EVAL, [T])
    runs = export_runs(rl, re_)
    R.counts["4M.export_input_runs"] = len(runs)
    lines, runs_meta = R.loop_lines()
    try:
        value, per_run, detail = export_trunc(runs, lines, runs_meta)
    except Refuse:
        R.extra["4M.completeness"] = {r: {"lines": sum(1 for ln in lines if ln.get("run_id") == r),
                                          "loops_started_matches": sum(1 for ln in lines if ln.get("run_id") == r)
                                          == (runs_meta.get(r) or {}).get("loops_started"),
                                          "not_started_empty": (runs_meta.get(r) or {}).get("not_started") == []}
                                      for r in runs}
        raise
    R.extra["4M"] = detail
    R.put(T, value)
    R.note(T, "truncated lines per run: " + ", ".join(f"{r} {per_run[r]}" for r in runs))


# ---------------------------------------------------------------------------------------------------------------
# 4N: the G3 re-derivation's console (part h285)

def iface_console_names(R: Run) -> list[str]:
    lines = R.text_lines(IFACE)
    s7 = [i for i, ln in enumerate(lines) if ln.startswith("## 7. ")]
    if len(s7) != 1:
        raise Refuse("pattern", "interface section 7 heading not found once")
    end7 = next((j for j in range(s7[0] + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
    tests = [m.group(1) for ln in lines[s7[0]:end7] if (m := re.match(r"^### 7\.[0-9]+ `([^`]+)`", ln))]
    members = [m.group(1) for i in section_range(lines, "## 8. ")
               if (m := re.match(r"^\|\s*(m[0-9]+)(?=[\s|])", lines[i]))]
    return ["same inputs as the runner"] + tests + ["holm bootstrap", "holm mixed"] + members + ["bh", "all agree"]


def report_tokens(rep: dict) -> tuple[int, str]:
    lines = rep.get("lines")
    if not isinstance(lines, dict):
        raise Refuse("input-damaged", "report.json's lines is not an object")
    if not isinstance(lines.get("all agree"), bool):
        raise Refuse("refused", "the all agree entry is missing or not a boolean")
    return len(lines), json.dumps(lines["all agree"])


def g_console(R: Run) -> None:
    TL, TA = "C91.lines", "C91.agree"
    rep = json_object(R.load(R.g3_report, pin_key=G3_REPORT_KEY), R.show(R.g3_report))
    R.require_pin(R.g3_report, [TL, TA])
    if rep.get("format") != REPORT_FORMAT or rep.get("run_id") != "g3-confirmatory":
        for t in (TL, TA):
            R.refuse(t, Refuse("refused", "report.json's format or run_id is not the confirmatory run's"))
    n, agree = report_tokens(rep)
    R.put(TL, n)
    R.put(TA, agree)
    lines = rep["lines"]
    R.load(IFACE)

    def keys_in_order():
        return list(lines) == iface_console_names(R)

    def keys_as_set():
        want = iface_console_names(R)
        return sorted(lines) == sorted(want) and len(set(want)) == len(want)
    R.xcheck("4N.keys_in_order", [TL, TA], keys_in_order)
    R.xcheck("4N.keys_as_set", [TL, TA], keys_as_set)
    others = [v for k, v in lines.items() if k != "all agree"]
    R.check("4N.all_agree_is_conjunction", all(isinstance(v, bool) for v in others)
            and lines["all agree"] == all(others), [TA])
    R.check("4N.all_agree_equals_verdict", rep.get("verdict") is lines["all agree"], [TA])
    R.check("4N.interface_sha256", rep.get("interface_sha256") == R.inputs[IFACE]["sha256"], [TL, TA])


# ---------------------------------------------------------------------------------------------------------------
# 4O: the V' flag's power at the MDD

def flag_power(t: float, m: float) -> tuple[float, int]:
    nd = statistics.NormalDist()
    p = (1 - nd.cdf(t - m)) + nd.cdf(-t - m)
    return p, int(format(100 * p, ".0f"))


def g_flag(R: Run) -> None:
    T = "C07.flag_power"
    nd = statistics.NormalDist()
    m = nd.inv_cdf(0.975) + nd.inv_cdf(0.80)
    (tt,), _ = read_text(R, PREREG, RX_FLAG_T, hint=743, purpose=T)
    t = float(num_text(tt))
    _, val = flag_power(t, m)
    R.put(T, val)
    m2 = Decimal(repr(m)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    def mdd():
        (g,), _ = read_text(R, PREREG, RX_MDD, hint=744, purpose="4O cross-check")
        return m2 == num_text(g)
    R.xcheck("4O.mdd_two_decimals", [T], mdd)
    R.check("4O.rounded_m_same_integer", flag_power(t, float(m2))[1] == val, [T])


# ---------------------------------------------------------------------------------------------------------------
# 4P: C5's mismatch with luna in the G1 pilot

def proposals_ratios(records: list[dict], sigma0) -> tuple[list[float], int, int]:
    """Per valid edit (a > 0) e = sd_dV / sigma0; skipped when either is null or not finite, or sigma0 <= 0."""
    out, edits, skipped = [], 0, 0
    for r in records:
        a = r.get("a")
        if not is_int(a):
            raise Refuse("input-damaged", "a proposals record has no integer a")
        if a <= 0 or r.get("status") != "valid":
            continue
        edits += 1
        sd = r.get("sd_dV")
        if not finite_num(sd) or not finite_num(sigma0) or sigma0 <= 0:
            skipped += 1
            continue
        out.append(float(sd) / float(sigma0))
    return out, edits, skipped


def g_mismatch(R: Run) -> None:
    T = "C36.pilot_mismatch"
    lines, _ = R.loop_lines()
    agent = [ln for ln in lines if ln.get("run_id") == "pilot-luna-20261010" and ln.get("proposer_label") == "luna-flex"
             and ln.get("arm") == "F1" and ln.get("n_val") == 200 and ln.get("done") is True]
    c5 = [ln for ln in lines if ln.get("run_id") == "pilot-controls-20261010" and ln.get("proposer_kind") == "c5"
          and ln.get("arm") == "F1" and ln.get("n_val") == 200 and ln.get("done") is True]
    cells_a = {(ln.get("instance_id"), ln.get("draw")) for ln in agent}
    cells_c = {(ln.get("instance_id"), ln.get("draw")) for ln in c5}
    shared = cells_a & cells_c
    R.counts.update({"4P.agent_loops": len(agent), "4P.agent_cells": len(cells_a), "4P.c5_loops": len(c5),
                     "4P.c5_cells": len(cells_c), "4P.shared_cells": len(shared)})
    R.check("4P.shared_cells_are_pilot_cells", shared == PILOT_CELLS, [T])
    pooled = {}
    files = []
    for side, sel in (("agent", agent), ("c5", c5)):
        kept = [ln for ln in sel if (ln.get("instance_id"), ln.get("draw")) in shared]
        es, n_edits, n_skip, torn = [], 0, 0, 0
        for ln in kept:
            p = R.raw_root / "loops" / ln["run_id"] / "loops" / ln["loop_id"] / "proposals.jsonl"
            data = R.load(p)
            files.append((R.show(p), R.inputs[R.show(p)]["sha256"]))
            recs, t = jsonl_records(data, R.show(p))
            torn += int(t)
            e, ne, ns = proposals_ratios(recs, ln.get("sigma0_ll"))
            es += e
            n_edits += ne
            n_skip += ns
        R.counts.update({f"4P.{side}_kept_loops": len(kept), f"4P.{side}_edits": n_edits,
                         f"4P.{side}_edits_skipped": n_skip, f"4P.{side}_torn_tails": torn})
        pooled[side] = es
    lines_txt = "".join(f"{p} {h}\n" for p, h in sorted(files))
    R.extra["4P.proposals"] = {"count": len(files), "sha256": sha256_bytes(lines_txt.encode("utf-8"))}
    if not pooled["agent"] or not pooled["c5"]:
        raise Refuse("refused", "a side has no edit ratio")
    med_a, med_c = statistics.median(pooled["agent"]), statistics.median(pooled["c5"])
    if not med_a > 0:
        raise Refuse("refused", "luna's median is not positive")
    r = med_c / med_a
    try:
        val = s1(r)
    except ValueError:
        raise Refuse("refused", "S1 needs a ratio of at least one") from None
    R.put(T, val)

    def prereg(which):
        (fc, fa), _ = read_text(R, PREREG, RX_MEDIANS, hint=636, purpose="4P cross-check")
        fig, med = (fc, med_c) if which == "c5" else (fa, med_a)
        d = num_text(fig)
        q = Decimal(1).scaleb(d.as_tuple().exponent) if d.as_tuple().exponent < 0 else Decimal(1)
        return Decimal(repr(med)).quantize(q, rounding=ROUND_HALF_UP) == d
    R.xcheck("4P.prereg_med_c5", [T], lambda: prereg("c5"))
    R.xcheck("4P.prereg_med_agent", [T], lambda: prereg("agent"))
    R.check("4P.nearest_integer_agrees",
            int(Decimal(repr(r)).to_integral_value(rounding=ROUND_HALF_UP)) == val, [T])


# ---------------------------------------------------------------------------------------------------------------
# 4Q: F0's share in H3

def g_share(R: Run) -> None:
    T = "C58.share_pct"
    (g,), line = read_text(R, PLAN, RX_F0_SHARE, hint=98, mode="search", purpose=T)
    val = int(g)
    R.put(T, val)
    R.note(T, f"source {PLAN}:{line}")
    R.xcheck("4Q.prereg_710", [T], lambda: num_text(
        read_text(R, PREREG, RX_F0_PREREG, hint=710, purpose="4Q cross-check")[0][0]) * 100 == val)
    R.xcheck("4Q.iface_7_6", [T], lambda: num_text(
        read_text(R, IFACE, RX_F0_IFACE, section="### 7.6 ", purpose="4Q cross-check")[0][0]) * 100 == val)


# ---------------------------------------------------------------------------------------------------------------
# 4R: the real-data loop sample

def sample_share(sample: dict) -> str:
    cells = sample.get("cells")
    gl, sl = sample.get("grid_loops"), sample.get("sampled_loops")
    if not isinstance(cells, dict) or not cells or not is_int(gl) or not is_int(sl) or gl <= 0:
        raise Refuse("input-damaged", "sample.json lacks cells, grid_loops or sampled_loops")
    shares, sd, ss = set(), 0, 0
    for c in cells.values():
        if not isinstance(c, dict):
            raise Refuse("input-damaged", "a cell is not an object")
        D, S = c.get("draws"), c.get("sampled_draws")
        if not isinstance(D, list) or not isinstance(S, list) or not D:
            raise Refuse("input-damaged", "a cell lacks its draws")
        if len(set(D)) != len(D) or len(set(S)) != len(S) or not set(S) <= set(D):
            raise Refuse("refused", "a cell's draws repeat or its sample is not inside them")
        shares.add(Fraction(len(S), len(D)))
        sd += len(D)
        ss += len(S)
    if len(shares) != 1 or sd != gl or ss != sl or Fraction(sl, gl) not in shares:
        raise Refuse("refused", "the cells' shares or the loop totals disagree")
    k = shares.pop() * 100
    if k.denominator != 1:
        raise Refuse("refused", "the share is not a whole percent")
    return f"{k.numerator}%"


def g_sample(R: Run) -> None:
    T = "C72.sample_share"
    s = json_object(R.load(SAMPLE), SAMPLE)
    R.require_pin(SAMPLE, [T])
    R.counts["4R.cells"] = len(s.get("cells") or {})
    R.put(T, sample_share(s))

    def design():
        sha = sha256_bytes(R.load(REAL_CONFIG))
        return isinstance(s.get("design_sha256"), list) and sha in s["design_sha256"]
    R.xcheck("4R.design_sha256_lists_config", [T], design)
    R.xcheck("4R.seed_string", [T], lambda: read_text(R, PREREG, RX_SEED, hint=680, purpose="4R cross-check")[0][0]
             == s.get("seed"))


# ---------------------------------------------------------------------------------------------------------------
# 4S: D6 read one-sided

def d6_counts(units: list[dict]) -> tuple[int, int, int]:
    by = {"v12": {}, "v10": {}}
    for u in units:
        v = u.get("variant")
        if v in by:
            if "prompt" not in u or "status" not in u:
                raise Refuse("input-damaged", "a unit lacks prompt or status")
            by[v][u["prompt"]] = u  # a later line replaces an earlier one
    shared = [k for k in by["v12"] if k in by["v10"]]

    def fail(u):
        return u["status"] in ("failed", "api_error")
    b = sum(1 for k in shared if fail(by["v12"][k]) and not fail(by["v10"][k]))
    c = sum(1 for k in shared if fail(by["v10"][k]) and not fail(by["v12"][k]))
    return b, c, len(shared)


def lower_tail(b: int, c: int, k: int) -> Fraction:
    n = b + c
    if n == 0:
        return Fraction(1)
    return Fraction(sum(math.comb(n, i) for i in range(k + 1)), 2 ** n)


def g_d6(R: Run) -> None:
    T = "D6.p_one"
    units = jsonl_strict(R.load(UNITS), UNITS)
    R.require_pin(UNITS, [T])
    b, c, shared = d6_counts(units)
    R.counts["4S.shared_prompts"] = shared
    p = lower_tail(b, c, b)
    R.put(T, p3(p))
    two = min(Fraction(1), 2 * lower_tail(b, c, min(b, c)))

    def mcn():
        try:
            from harness.diag import mcnemar_exact  # noqa: PLC0415
        except Exception as e:  # noqa: BLE001 - an import failure makes the cross-check a "no"
            raise Refuse("import", f"harness.diag ({type(e).__name__})") from None
        return float(two) == mcnemar_exact(b, c)
    R.xcheck("4S.mcnemar_exact_two_sided", [T], mcn)
    R.xcheck("4S.prereg_1503_two_sided", [T], lambda: same_figure(
        p3(two), read_text(R, PREREG, RX_TWO_SIDED, hint=1503, purpose="4S cross-check")[0][0].rstrip(".")))
    R.check("4S.direction_b_below_c", b < c, [T])


# ---------------------------------------------------------------------------------------------------------------
# 4T: the design review's prior

def g_prior(R: Run) -> None:
    TL, TH = "PR.prior_k100_lo", "PR.prior_k100_hi"
    (lo, hi), line = read_text(R, PLAN, RX_PRIOR, hint=(449, 450), mode="search", purpose="4T")
    R.put(TL, lo)
    R.put(TH, hi)
    R.note(TL, f"source {PLAN}:{line}")
    R.note(TH, f"source {PLAN}:{line}")
    R.xcheck("4T.premise_check", [TL, TH], lambda: read_text(R, PREMISE, RX_PRIOR_PREMISE, hint=202, mode="search",
                                                             purpose="4T cross-check")[0] == (lo, hi))


# ---------------------------------------------------------------------------------------------------------------
# 4U: admission criterion 3 at G1

def crit3(lines: list[dict]) -> tuple[dict, dict]:
    per = {}
    absent = 0
    for ln in lines:
        q = ln.get("quality")
        nl = q.get("n_labelled") if isinstance(q, dict) else None
        ni = q.get("n_improving") if isinstance(q, dict) else None
        if not is_int(nl) or not is_int(ni):
            absent += 1
            nl, ni = 0, 0
        L, I_ = per.get(ln.get("instance_id"), (0, 0))
        per[ln.get("instance_id")] = (L + nl, I_ + ni)
    rates = {i: Fraction(I_, L) for i, (L, I_) in per.items() if L > 0}
    fails = sum(1 for i, (L, I_) in per.items() if L > 0 and (10 * I_ < L or 10 * I_ > 9 * L))
    return {"rates": rates, "fails": fails}, {"lines_without_quality": absent,
                                              "instances_without_label": sum(1 for L, _ in per.values() if L == 0),
                                              "instances_with_rate": len(rates)}


def g_crit3(R: Run) -> None:
    TMIN, TMAX, TF = "S3.crit3_rate_min", "S3.crit3_rate_max", "S3.crit3_natural_fail"
    lines, _ = R.loop_lines()
    sel = [ln for ln in lines if ln.get("run_id") == "pilot-luna-20261010" and ln.get("proposer_label") == "luna-flex"
           and ln.get("arm") == "F1"]
    R.counts["4U.lines"] = len(sel)
    R.counts["4U.lines_not_done"] = sum(1 for ln in sel if ln.get("done") is not True)
    res, cnt = crit3(sel)
    for k, v in cnt.items():
        R.counts[f"4U.{k}"] = v
    rates = res["rates"]
    if not rates:
        raise Refuse("refused", "no instance has a labelled attempt")
    lo, hi = min(rates.values()), max(rates.values())
    R.put(TMIN, float(lo))
    R.put(TMAX, float(hi))
    R.put(TF, res["fails"])

    def named():
        (imin, imax), _ = read_text(R, PREREG, RX_CRIT3, hint=303, purpose="4U cross-check")
        at_lo = [i for i, r in rates.items() if r == lo]
        at_hi = [i for i, r in rates.items() if r == hi]
        return at_lo == [imin] and at_hi == [imax]
    R.xcheck("4U.prereg_303_instances", [TMIN, TMAX], named)


# ---------------------------------------------------------------------------------------------------------------
# 4V: optional rerun of the two oracle tests (no token)

def rerun_oracle_tests(R: Run, out: Path) -> None:
    rr = out / "rerun"
    rr.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for v in THREAD_VARS:
        env[v] = "1"
    cmd = ["uv", "run", "pytest", "tests/test_oracle_admitted.py", "tests/test_oracle_full_joint.py", "-s", "-q",
           "-p", "no:cacheprovider"]
    try:
        proc = subprocess.run(cmd, cwd=R.repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except OSError as e:
        R.extra["4V"] = {"command": " ".join(cmd), "exit_code": None, "error": type(e).__name__}
        R.not_run("4V.dp_obs", "the rerun did not start")
        R.not_run("4V.fulljoint_spread", "the rerun did not start")
        return
    (rr / "pytest_stdout.txt").write_bytes(proc.stdout)
    R.extra["4V"] = {"command": " ".join(cmd), "exit_code": proc.returncode}
    lines = split_lines(proc.stdout.decode("utf-8", errors="replace"))
    for name, tok, fn in (("4V.dp_obs", "C01.dp_obs", lambda: max(transcript_dp(lines)[0].values())[0]),
                          ("4V.fulljoint_spread", "S3.fulljoint_spread",
                           lambda: max(transcript_fj(lines).values())[0])):
        if tok not in R.values:
            R.not_run(name, "token not computed")
            continue
        R.xcheck(name, [], lambda fn=fn, tok=tok: _guard(lambda: u1(fn()) == R.values[tok]))


# ---------------------------------------------------------------------------------------------------------------
# the run

GROUPS = [
    (["C02.max_diff", "C02.rows_m"], g_invariance),
    (["C01.adv_err"], g_adv),
    (["C01.cards"], g_cards),
    (["C01.dp_bound"], g_dp_bound),
    (["C01.dp_obs"], g_dp_obs),
    (["S3.fulljoint_spread"], g_fulljoint),
    (["C03.resolution"], g_resolution),
    (["S3.gibbs_bound"], g_gibbs),
    (["C04.n", "C04.pass"], g_spot),
    (["C05.probes", "C05.passed", "C05.image"], g_redteam),
    (["C43.claim_pts", "C44.claim_pts"], g_claims),
    (["C43.gain_pts", "C44.gain_pts"], g_gain),
    (["C85.export_trunc"], g_export),
    (["C91.lines", "C91.agree"], g_console),
    (["C07.flag_power"], g_flag),
    (["C36.pilot_mismatch"], g_mismatch),
    (["C58.share_pct"], g_share),
    (["C72.sample_share"], g_sample),
    (["D6.p_one"], g_d6),
    (["PR.prior_k100_lo", "PR.prior_k100_hi"], g_prior),
    (["S3.crit3_rate_min", "S3.crit3_rate_max", "S3.crit3_natural_fail"], g_crit3),
]


def compute(R: Run) -> None:
    for toks, fn in GROUPS:
        R.group(toks, fn)
    for t in R.part_tokens:
        if t not in R.values and t not in R.not_computed:
            R.refuse(t, Refuse("internal", "not reached"))


def typed_values(R: Run) -> dict:
    out = {}
    for t in R.part_tokens:
        if t not in R.values:
            continue
        v, f = R.values[t], FORMATS[t]
        if f == "int":
            if not is_int(v):
                raise TypeError(f"{t} is not an integer")
        elif f == "raw":
            if not isinstance(v, str):
                raise TypeError(f"{t} is not a string")
        else:
            if not finite_num(v):
                raise TypeError(f"{t} is not a finite number")
            v = float(v)
        out[t] = v
    return out


def git_state(repo: Path) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, capture_output=True,
                            text=True, check=True).stdout
        return {"commit": commit, "dirty_tracked": bool(st.strip())}
    except (OSError, subprocess.CalledProcessError) as e:
        return {"commit": None, "dirty_tracked": None, "error": type(e).__name__}


def write_bytes_lf(path: Path, obj) -> str:
    data = (json.dumps(obj, indent=1, ensure_ascii=True) + "\n").encode("utf-8")
    path.write_bytes(data)
    return sha256_bytes(data)


def run(args) -> int:
    t0, c0 = dt.datetime.now(dt.timezone.utc), time.process_time()
    out = Path(args.out).resolve()
    for name in ("values.json", "meta.json", "rerun/pytest_stdout.txt"):
        if (out / name).exists():
            print(f"refused: {out.as_posix()} already holds {name}", file=sys.stderr)
            return 3
    if args.part in ("n100", "h285", "all") and not args.loops_out:
        print("error: --loops-out is required for this part", file=sys.stderr)
        return 3
    if args.part in ("h285", "all") and not args.g3_out:
        print("error: --g3-out is required for this part", file=sys.stderr)
        return 3
    out.mkdir(parents=True, exist_ok=True)
    R = Run(args.repo_root, args.part, raw_root=args.raw_root, loops_out=args.loops_out, g3_out=args.g3_out,
            g3_report=args.g3_report)
    compute(R)
    if args.rerun_oracle_tests:
        rerun_oracle_tests(R, out)
    else:
        R.not_run("4V.dp_obs", "--rerun-oracle-tests not given")
        R.not_run("4V.fulljoint_spread", "--rerun-oracle-tests not given")
    values = typed_values(R)
    vobj = {"unit": UNIT, "part": args.part, "values": values,
            "notes": {t: "; ".join(R.notes[t]) for t in R.part_tokens if t in R.notes},
            "not_computed": {t: R.not_computed[t] for t in R.part_tokens if t in R.not_computed}}
    outputs = {"values.json": write_bytes_lf(out / "values.json", vobj)}
    rp = out / "rerun" / "pytest_stdout.txt"
    if rp.exists():
        outputs["rerun/pytest_stdout.txt"] = sha256_bytes(rp.read_bytes())
    sheet = R.resolve(SHEET)
    extra = dict(R.extra)
    meta = {
        "unit": UNIT, "part": args.part, "sheet": SHEET,
        "sheet_sha256": sha256_bytes(sheet.read_bytes()) if sheet.exists() else None,
        "command": [Path(sys.executable).name, "-m", "analysis.rederive.texts"] + list(sys.argv[1:]),
        "git": git_state(R.repo),
        "started_utc": t0.isoformat(), "ended_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cpu_seconds": time.process_time() - c0,
        "python": sys.version, "platform": platform.platform(),
        "roots": {"repo_root": R.repo.as_posix(), "raw_root": R.show(R.raw_root),
                  "loops_out": R.show(R.loops_out) if R.loops_out else None,
                  "g3_out": R.show(R.g3_out) if R.g3_out else None, "g3_report": R.show(R.g3_report)},
        "inputs": sorted(R.inputs.values(), key=lambda x: x["path"]),
        "reads": R.reads, "counts": R.counts, "cross_checks": R.checks, "cross_check_details": R.check_details,
        "details": extra, "not_computed_classes": {t: R.reason_class[t] for t in R.not_computed},
        "rerun_exit_code": (R.extra.get("4V") or {}).get("exit_code"),
        "seed_scheme": None, "outputs": outputs,
    }
    meta_sha = write_bytes_lf(out / "meta.json", meta)
    # console: counts, paths and sha256s only
    pinned = [x for x in R.inputs.values() if x["pin_expected"] is not None]
    passed = sorted(k for k, v in R.checks.items() if v == "yes")
    failed = sorted(k for k, v in R.checks.items() if v == "no")
    notrun = sorted(k for k, v in R.checks.items() if v == "not run")
    print(f"texts: part {args.part}")
    print(f"tokens computed: {len(values)}; not computed: {len(R.not_computed)}")
    print(f"inputs read: {len(R.inputs)}; pinned: {len(pinned)}; pins matched: "
          f"{sum(1 for x in pinned if x['pin_match'])}")
    print(f"cross-checks passed: {len(passed)}; failed: {len(failed)}" + (f" ({', '.join(failed)})" if failed else ""))
    print(f"cross-checks not run: {len(notrun)}" + (f" ({', '.join(notrun)})" if notrun else ""))
    print(f"wrote {(out / 'values.json').as_posix()} sha256 {outputs['values.json']}")
    print(f"wrote {(out / 'meta.json').as_posix()} sha256 {meta_sha}")
    if R.not_computed:
        for t in R.part_tokens:
            if t in R.not_computed:
                print(f"not computed: {t} {R.reason_class[t]}", file=sys.stderr)
        return 2
    return 0


# ---------------------------------------------------------------------------------------------------------------
# --self-test: synthetic inputs, one case per parser and rule

def self_test() -> int:
    results = []

    def case(name, fn):
        try:
            ok = bool(fn())
        except Exception as e:  # noqa: BLE001 - a self-test case reports any failure as a fail
            ok = False
            name = f"{name} ({type(e).__name__})"
        results.append((name, ok))
        print(("pass " if ok else "FAIL ") + name)

    # rounding forms on boundary cases
    case("F2 respelled exponent", lambda: f2(1.0) == "1.0e0" and f2(0.000123) == "1.2e-4" and f2(2.5e-10) == "2.5e-10")
    case("F2 rounding across a decade", lambda: f2(9.96e-8) == "1.0e-7")
    case("U1 mantissa exactly one", lambda: u1(Decimal("1e-7")) == "1e-7" and u1(Decimal("1.0e-7")) == "1e-7")
    case("U1 ceiling", lambda: u1(Decimal("1.01e-7")) == "2e-7" and u1(Decimal("2.0e-3")) == "2e-3")
    case("U1 ceiling to ten", lambda: u1(Decimal("9.1e-8")) == "1e-7" and u1(Decimal("9.5e0")) == "1e1")
    case("N1 exact half up", lambda: n1(Decimal("2.5e-3")) == "3e-3" and n1(Decimal("1.49e-2")) == "1e-2"
         and n1(Decimal("9.5e-8")) == "1e-7")
    case("DEC", lambda: dec_of(Decimal("9.99e-4")) == "1e-4" and dec_of(Decimal("1e-3")) == "1e-3"
         and dec_of(0.00099) == "1e-4" and dec_of(1.0) == "1e0" and dec_of(-0.003) == "1e-3")
    case("S1", lambda: s1(2.5) == 3 and s1(9.5) == 10 and s1(14.9) == 10 and s1(15.0) == 20 and s1(95.0) == 100
         and s1(1.0) == 1 and s1(1.49) == 1)

    def s1_below_one():
        try:
            s1(0.5)
        except ValueError:
            return True
        return False
    case("S1 refuses r < 1", s1_below_one)
    case("P3 exact halves and ends", lambda: p3(Fraction(1, 2000)) == "0.001" and p3(Fraction(3, 2000)) == "0.002"
         and p3(Fraction(1999, 2000)) == "1.000" and p3(Fraction(1, 3)) == "0.333" and p3(Fraction(0)) == "0.000"
         and p3(Fraction(1)) == "1.000")
    case("TP", lambda: tp(Decimal("2.5E-13")) == "2.5 × 10^−13" and tp(Decimal("1E-12")) ==
         "1 × 10^−12" and tp(Decimal("3")) == "3 × 10^0" and tp(Decimal("2.50E5")) == "2.5 × 10^5")
    case("TP of eps^2/4 at eps 1e-6", lambda: tp(gibbs_bound(Decimal("0.000001"))) == "2.5 × 10^−13")
    case("gain check at eps 1e-6", lambda: gibbs_gain_check(Decimal("0.000001"),
                                                            gibbs_bound(Decimal("0.000001")))[0])
    case("gain check rejects a wrong bound", lambda: not gibbs_gain_check(Decimal("0.000001"),
                                                                          Decimal("5E-13"))[0])

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        def repo(name, files: dict, pins_override=None, part="all", **kw):
            root = base / name
            for rel, content in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
            pins = {}
            for rel in files:
                pins[rel] = sha256_bytes((root / rel).read_bytes())
            if pins_override:
                pins.update(pins_override)
            for k in ("loops_out", "g3_out", "g3_report"):
                if kw.get(k):
                    kw[k] = root / kw[k]
            return Run(root, part, pins=pins, **kw)

        def card(i, n_classes=2):
            return json.dumps({"instance_id": f"pool-00{i}", "n_classes": n_classes,
                               "meta": {"admission": {"card_hash": f"h{i}"}}})
        cards3 = {f"instances/pool-00{i}.json": card(i) for i in range(3)}

        # 4A.1 reads
        text = "\n".join(["filler"] * 9 + ["the value is 42 here", "other"]) + "\n"

        def read_pinned():
            R = repo("t1", {"a.md": text})
            return read_text(R, "a.md", r"value is ([0-9]+)", hint=10)[0] == ("42",)

        def read_wrong_line():
            R = repo("t2", {"a.md": text})
            try:
                read_text(R, "a.md", r"value is ([0-9]+)", hint=9)
            except Refuse as e:
                return e.cls == "pattern"
            return False

        def read_pin_differs_once():
            R = repo("t3", {"a.md": text}, {"a.md": "0" * 64})
            g, line = read_text(R, "a.md", r"value is ([0-9]+)", hint=3)
            return g == ("42",) and line == 10 and R.reads[-1]["line_used"] == 10

        def read_pin_differs_twice():
            R = repo("t4", {"a.md": text + "the value is 7 too\n"}, {"a.md": "0" * 64})
            try:
                read_text(R, "a.md", r"value is ([0-9]+)", hint=10)
            except Refuse as e:
                return e.cls == "text-changed" and "2 times" in e.detail
            return False

        def read_section():
            t = "# T\n## 7. x\n### 7.4 `a`: a\nthe claim at_most(0.05)\n### 7.5 `b`: b\nthe claim at_most(0.07)\n"
            R = repo("t5", {"i.md": t})
            return read_text(R, "i.md", RX_IFACE_75, section="### 7.5 ")[0] == ("0.07",)
        case("4A.1 pinned hint line", read_pinned)
        case("4A.1 pattern not on the pinned line", read_wrong_line)
        case("4A.1 pin differs, found once by search", read_pin_differs_once)
        case("4A.1 pin differs, found twice by search", read_pin_differs_twice)
        case("4A.1 section-scoped read", read_section)

        # 4B invariance
        def inv_rec(cardi, n, path, d0):
            return json.dumps({"card": f"pool-00{cardi}", "n": n, "path": path, "max_abs_d_r0": d0,
                               "max_abs_d_r1": 0.0, "bit_identical_r1": True, "card_hash_ok": True,
                               "oracle_sha_start": "s", "oracle_sha_end": "s"})

        def inv_files(extra20="", pit_n=20):
            a = [inv_rec(i, 20, "class", 1e-9 * (i + 1)) for i in range(3)] + \
                [inv_rec(i, pit_n if i == 0 else 20, "pit", 3.21e-8 if i == 2 else 1e-10) for i in range(3)]
            b = [inv_rec(i, 100, p, None if p == "pit" else 2e-9) for i in range(3) for p in ("class", "pit")]
            return {INV20: "\n".join(a) + "\n" + extra20, INV100: "\n".join(b) + "\n", **cards3}

        def inv_ok():
            R = repo("b1", inv_files())
            g_invariance(R)
            return (R.values.get("C02.max_diff") == "3.2e-8" and R.values.get("C02.rows_m") == 360 / 10 ** 6
                    and R.counts["4B.max_abs_d_r0_nulls"] == 3 and R.checks["4B.class_max_equals_value"] == "no"
                    and R.checks["4B.cards_and_sizes"] == "yes")

        def inv_dup():
            R = repo("b2", inv_files(extra20=inv_rec(0, 20, "class", 1e-9) + "\n"))
            R.group(["C02.max_diff", "C02.rows_m"], g_invariance)
            return set(R.not_computed) == {"C02.max_diff", "C02.rows_m"}

        def inv_unequal():
            R = repo("b3", inv_files(pit_n=21))
            R.group(["C02.max_diff", "C02.rows_m"], g_invariance)
            return "C02.rows_m" in R.not_computed and "C02.max_diff" in R.values
        case("4B invariance values and cross-checks", inv_ok)
        case("4B a duplicate record refuses both", inv_dup)
        case("4B unequal path sums refuse rows_m", inv_unequal)

        # 4C repro text
        def repro():
            t = ("1 class: ACCEPTS wrong answer |dP|=2.5e-04 rows 10\n"
                 "1 pit: ACCEPTS (no dP field)\n"
                 "2 class: RAISED ValueError |dP|=9.0e-01\n"
                 "3 class: ACCEPTS |dP|=9.9e-03\n"
                 "# exit 0\n")
            R = repo("c1", {REPRO: t})
            R.group(["C01.adv_err"], g_adv)
            return (R.values.get("C01.adv_err") == "1e-3" and R.counts["4C.silent_lines"] == 2
                    and R.counts["4C.accepts_without_dp"] == 1 and R.counts["4C.raised_lines"] == 1)
        case("4C silent and loud lines", repro)

        # 4E, 4F transcript
        tr_ok = ("# provenance\n# command\n"
                 "  pool-000: max|dP| 3.1e-12, oracle err max 1e-3\n"
                 "  pool-001: max|dP| 1.0e-11, oracle err max 1e-3\n"
                 "  pool-002: max|dP| 9.5e-12, oracle err max 1e-3\n"
                 "  pool-007: max spread of (full joint - blanket) over z: 9.5e-14\n"
                 "  pool-009: max spread of (full joint - blanket) over z: 2.0e-15\n"
                 "  pool-035: max spread of (full joint - blanket) over z: 1.0e-15\n"
                 "  gen-a: max spread of (full joint - blanket) over z: 3.0e-15\n")

        def transcript_ok():
            R = repo("e1", {TRANSCRIPT: tr_ok, **cards3})
            R.group(["C01.dp_obs"], g_dp_obs)
            R.group(["S3.fulljoint_spread"], g_fulljoint)
            return (R.values.get("C01.dp_obs") == "1e-11" and R.values.get("S3.fulljoint_spread") == "1e-13"
                    and R.checks["4F.names_include_listed_cards"] == "yes" and R.checks["4F.n1_equals_u1"] == "yes")

        def transcript_missing_card():
            t = tr_ok.replace("  pool-002: max|dP| 9.5e-12, oracle err max 1e-3\n", "")
            R = repo("e2", {TRANSCRIPT: t, **cards3})
            R.group(["C01.dp_obs"], g_dp_obs)
            return "C01.dp_obs" in R.not_computed
        case("4E/4F both line forms, rounding up across a decade", transcript_ok)
        case("4E a missing card refuses", transcript_missing_card)

        # 4E test file with zero, one and two assertion lines
        def testfile(nlines):
            body = ["# filler"] * 59 + (["    assert dP <= 1e-9"] if nlines >= 1 else ["    pass"])
            body += ["    assert dP <= 1e-8"] * (nlines - 1)
            return "\n".join(body) + "\n"

        def assert_lines(k, expect_ok):
            R = repo(f"f{k}", {TEST_ADMITTED: testfile(k)})
            R.group(["C01.dp_bound"], g_dp_bound)
            return (R.values.get("C01.dp_bound") == "1e-9") if expect_ok else ("C01.dp_bound" in R.not_computed)
        case("4E test file with zero assertion lines", lambda: assert_lines(0, False))
        case("4E test file with one assertion line", lambda: assert_lines(1, True))
        case("4E test file with two assertion lines", lambda: assert_lines(2, False))

        # 4I spot check: a repeated id; 4J red team: a non-probe entry
        def spot_repeat():
            meta = {"instances": [{"instance_id": "pool-000", "card_hash": "h0", "status": "pass"},
                                  {"instance_id": "pool-000", "card_hash": "h0", "status": "fail"}],
                    "exit_reason": "completed"}
            R = repo("i1", {SPOT_META: json.dumps(meta), SPOT_SUMMARY: "# x\n## Result\n\n    pool-000: pass\n",
                            **cards3})
            R.group(["C04.n", "C04.pass"], g_spot)
            return set(R.not_computed) == {"C04.n", "C04.pass"}

        def spot_ok():
            inst = [{"instance_id": f"pool-00{i}", "card_hash": f"h{i}", "status": s}
                    for i, s in enumerate(("pass", "fail", "pass"))]
            summ = "# x\n## Result\n\n" + "".join(f"    {x['instance_id']}: {x['status']}\n" for x in inst) + "\n## Next\n"
            R = repo("i2", {SPOT_META: json.dumps({"instances": inst, "exit_reason": "completed"}),
                            SPOT_SUMMARY: summ, **cards3})
            R.group(["C04.n", "C04.pass"], g_spot)
            return (R.values.get("C04.n") == 3 and R.values.get("C04.pass") == 2
                    and all(R.checks[k] == "yes" for k in ("4I.summary_result_block", "4I.ids_are_cards",
                                                            "4I.card_hashes", "4I.exit_completed")))

        def redteam():
            rep = {"a": {"passed": True}, "b": {"passed": False}, "c": {"passed": True}, "summary": {"n": 3},
                   "version": "x"}
            meta = {"image_id": "sha256:" + "ab12cd34" + "0" * 56, "git_dirty": False, "passed": False,
                    "exit_reason": "completed"}
            R = repo("j1", {RT_REPORT: json.dumps(rep), RT_META: json.dumps(meta, indent=1)})
            R.group(["C05.probes", "C05.passed", "C05.image"], g_redteam)
            return (R.values.get("C05.probes") == 3 and R.values.get("C05.passed") == 2
                    and R.values.get("C05.image") == "sha256:ab12cd34" and R.counts["4J.non_probe_entries"] == 2
                    and R.checks["4J.meta_passed_iff_all_probes"] == "yes")

        def redteam_repeat():
            R = repo("j2", {RT_REPORT: '{"a": {"passed": true}, "a": {"passed": false}}',
                            RT_META: json.dumps({"image_id": "sha256:" + "f" * 64})})
            R.group(["C05.probes", "C05.passed", "C05.image"], g_redteam)
            return {"C05.probes", "C05.passed"} <= set(R.not_computed) and "C05.image" in R.values
        case("4I a repeated instance id refuses", spot_repeat)
        case("4I counts and cross-checks", spot_ok)
        case("4J a non-probe entry is not a probe", redteam)
        case("4J a repeated probe name refuses", redteam_repeat)

        # 4S units: a repeated (variant, prompt) and an api_error unit
        def units():
            us = [{"variant": "v12", "prompt": "p1", "status": "valid"},
                  {"variant": "v12", "prompt": "p1", "status": "failed"},  # replaces the first
                  {"variant": "v10", "prompt": "p1", "status": "valid"},
                  {"variant": "v12", "prompt": "p2", "status": "valid"},
                  {"variant": "v10", "prompt": "p2", "status": "api_error"},
                  {"variant": "v12", "prompt": "p3", "status": "valid"},
                  {"variant": "v10", "prompt": "p3", "status": "failed"},
                  {"variant": "v12", "prompt": "p4", "status": "valid"},  # not shared
                  {"variant": "v11", "prompt": "p2", "status": "failed"}]
            b, c, shared = d6_counts(us)
            p = lower_tail(b, c, b)  # n = 3, P(X <= 1) = 4/8
            return (b, c, shared) == (1, 2, 3) and p == Fraction(1, 2) and p3(p) == "0.500"
        case("4S repeated unit and api_error", units)
        case("4S no discordant pair gives p = 1", lambda: lower_tail(0, 0, 0) == 1 and p3(lower_tail(0, 0, 0)) == "1.000")

        # 4R sample shares
        def sample_unequal():
            s = {"cells": {"a/n=200": {"draws": [0, 1, 2, 3], "sampled_draws": [0]},
                           "b/n=200": {"draws": [0, 1], "sampled_draws": [1]}}, "grid_loops": 6, "sampled_loops": 2}
            try:
                sample_share(s)
            except Refuse:
                return True
            return False

        def sample_equal():
            s = {"cells": {"a/n=200": {"draws": [0, 1, 2, 3], "sampled_draws": [0]},
                           "b/n=200": {"draws": [4, 5, 6, 7], "sampled_draws": [5]}}, "grid_loops": 8,
                 "sampled_loops": 2}
            return sample_share(s) == "25%"
        case("4R unequal shares refuse", sample_unequal)
        case("4R equal shares", sample_equal)

        # 4U loop lines: an instance at exactly 10%, one with no labelled attempt
        def crit3_case():
            ls = [{"instance_id": "a", "quality": {"n_labelled": 6, "n_improving": 1}},
                  {"instance_id": "a", "quality": {"n_labelled": 4, "n_improving": 0}},   # a: 1/10, at the bound
                  {"instance_id": "b", "quality": {"n_labelled": 0, "n_improving": 0}},   # b: no labelled attempt
                  {"instance_id": "c", "quality": {"n_labelled": 10, "n_improving": 0}},  # c: 0 -> fails
                  {"instance_id": "d", "quality": {"n_labelled": 10, "n_improving": 9}},  # d: 90%, at the bound
                  {"instance_id": "e", "quality": None}]
            res, cnt = crit3(ls)
            return (res["fails"] == 1 and set(res["rates"]) == {"a", "c", "d"}
                    and cnt["instances_without_label"] == 2 and cnt["lines_without_quality"] == 1)
        case("4U a rate at 10% is inside; an unlabelled instance is left out", crit3_case)

        # 4M an incomplete run, and a complete one
        def export_case():
            lines = [{"run_id": "r1", "loop_id": "l1", "truncated": False},
                     {"run_id": "r1", "loop_id": "l2", "truncated": True},
                     {"run_id": "r2", "loop_id": "l1", "truncated": False}]
            runs = {"r1": {"loops_started": 2, "not_started": []}, "r2": {"loops_started": 2, "not_started": []}}
            try:
                export_trunc(["r1", "r2"], lines, runs)
                return False
            except Refuse as e:
                if e.cls != "incomplete":
                    return False
            runs["r2"]["loops_started"] = 1
            v, per, _ = export_trunc(["r1", "r2"], lines, runs)
            lines[1]["truncated"] = False
            v2, _, _ = export_trunc(["r1", "r2"], lines, runs)
            runs["r2"]["not_started"] = ["l9"]
            try:
                export_trunc(["r1", "r2"], lines, runs)
                return False
            except Refuse:
                pass
            return v == "r1" and per == {"r1": 1, "r2": 0} and v2 == "none" and \
                export_runs({"b6": {"input_runs": ["r1"]}}, {"input_runs": ["r2", "r1"]}) == ["r1", "r2"]
        case("4M an incomplete run refuses; the empty-list word", export_case)

        # 4N report whose all agree disagrees with the other lines
        def report_case():
            iface = ("# I\n## 7. The tests\n### 7.1 `t1`: x\n### 7.2 `t2`: y\n## 8. Members\n\n| Member | a |\n|---|---|\n"
                     "| m01 (R11) | a |\n| m02 | b |\n## 9. Next\n")
            names = ["same inputs as the runner", "t1", "t2", "holm bootstrap", "holm mixed", "m01", "m02", "bh",
                     "all agree"]
            lines = {k: True for k in names}
            lines["t2"] = False
            rep = {"format": REPORT_FORMAT, "run_id": "g3-confirmatory", "lines": lines, "verdict": True,
                   "interface_sha256": sha256_bytes(iface.encode())}
            R = repo("n1", {IFACE: iface, "rep.json": json.dumps(rep)}, g3_report="rep.json")
            R.pins[G3_REPORT_KEY] = sha256_bytes(json.dumps(rep).encode())
            R.group(["C91.lines", "C91.agree"], g_console)
            return (R.values.get("C91.lines") == 9 and R.values.get("C91.agree") == "true"
                    and R.checks["4N.all_agree_is_conjunction"] == "no" and R.checks["4N.keys_in_order"] == "yes"
                    and R.checks["4N.all_agree_equals_verdict"] == "yes" and R.checks["4N.interface_sha256"] == "yes")
        case("4N all agree disagreeing with the other lines", report_case)

        # 4L a g3 values.json with a token in not_computed
        def g3_case():
            vj = {"unit": "g3", "values": {"C44.gain": 0.0625}, "not_computed": {"C43.gain": "inputs only on the 285H"}}
            R = repo("l1", {"g3/values.json": json.dumps(vj)}, g3_out="g3")
            R.group(["C43.gain_pts", "C44.gain_pts"], g_gain)
            return (R.not_computed.get("C43.gain_pts", "").startswith("g3") and R.values.get("C44.gain_pts") == 6.25
                    and "inputs only on the 285H" in "; ".join(R.notes.get("C43.gain_pts", [])))
        case("4L a g3 token in not_computed", g3_case)

        # 4P edit ratios
        def ratios_case():
            recs = [{"a": 0, "status": "valid", "sd_dV": 1.0}, {"a": 1, "status": "valid", "sd_dV": 0.5},
                    {"a": 2, "status": "failed", "sd_dV": 0.7}, {"a": 3, "status": "valid", "sd_dV": None},
                    {"a": 4, "status": "valid"}, {"a": 5, "status": "valid", "sd_dV": 0.25}]
            e, n, sk = proposals_ratios(recs, 0.5)
            e2, _, sk2 = proposals_ratios(recs, None)
            return e == [1.0, 0.5] and n == 4 and sk == 2 and e2 == [] and sk2 == 4
        case("4P valid edits, nulls skipped", ratios_case)

        def torn_case():
            data = b'{"a": 0}\n{"a": 1}\n{"a": 2'
            recs, torn = jsonl_records(data, "x")
            try:
                jsonl_records(b'{"a": 0}\n{"a": \n', "x")
                return False
            except Refuse:
                pass
            return len(recs) == 2 and torn
        case("4P torn last line ignored, damaged line refuses", torn_case)

    failed = [n for n, ok in results if not ok]
    print(f"self-test: {len(results) - len(failed)} passed, {len(failed)} failed")
    return 0 if not failed else 3


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.rederive.texts", description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--part", choices=["n100", "h285", "all"], default="n100")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--raw-root", default=None, help="default <repo-root>/results/raw")
    ap.add_argument("--loops-out")
    ap.add_argument("--g3-out")
    ap.add_argument("--g3-report", default=None,
                    help="default <raw-root>/g3-rederive/g3-confirmatory/report.json")
    ap.add_argument("--rerun-oracle-tests", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return 0 if e.code in (0, None) else 3
    try:
        if args.self_test:
            return self_test()
        if not args.out:
            print("error: --out is required", file=sys.stderr)
            return 3
        return run(args)
    except Exception as e:  # noqa: BLE001 - exit 3 prints only the exception's type
        print(f"error: {type(e).__name__}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
