"""Machine profiles: which machine a run is for, its time limits and prompt figures, and its CPU slots
(docs/h285-support-design.md).

    uv run python -m harness.machines show [--profile h285]   # the profile, its scaled limits and prompt figures
    uv run python -m harness.machines readings                # the 285H factor's candidate readings (design §4)
    uv run python -m harness.machines host                    # what this machine declares and what it is

The study's time limits (fit 300 s; predict 30 s + 270 s per 10^6 rows, at least 60 s; F0's CV container 1,500 s)
and the prompt's figures (the predict budget per 20,000 rows, the speed line's 6 seconds) were set on the N100, the
reference machine. A profile for another machine has a **time factor**: seconds on that machine per second on the N100
for the same work. A run config names its profile (``machine``; absent means the reference), and every limit and
prompt figure of its loops is the N100's times the factor, so a proposal gets the same budget in work on either machine
(option (a) of the 2026-10-08 night entry in results/decisions.md).

- **The reference profile changes nothing.** A spec for the N100 carries no machine field, so its spec.json, its
  limits, its prompts, its template version and its experiment key are those before profiles existed, byte for byte.
  A spec for another profile records the profile's name and factor (``LoopSpec.machine``, ``machine_time_factor``),
  which the experiment key holds, so loops on different machines never share a cell.
- **Identity.** A machine says which profile it is in ``private/machine_id`` (gitignored, one line: the profile name),
  or in the environment variable ``BLL_MACHINE``, which wins (the test suite sets it to ``n100``). A detached run
  (``bottomless.detach``, started through WMI) does not inherit a variable set in a shell, so for runs the file is
  the declaration; the file is the checkout's own (under its root). The runner refuses
  a real-sandbox session or ``prepare`` unless the host declares the config's profile *and* its processor and logical
  processor count are the profile's (``check_host``): a copied ``private/`` folder cannot make one machine pass as the
  other. The red-team records the machine it ran on, and the paid-run gate accepts only a record of this host's
  machine (``host_machine``: a host that declares nothing is the N100, if its hardware is the N100's).
- **CPU slots.** ``host_slots`` is the declared profile's slot count when the host matches it, and otherwise the
  smallest slot count of any profile (fewer slots: the safe direction). ``harness.slots.N_SLOTS`` reads it at import.
- **Provisional values.** A profile marked ``provisional`` has a factor and a slot count not yet decided by the
  researcher; the runner refuses a paid run on it (``runner.refuse_unsupported``).

This module is infra (``config.INFRA_FILES``): the values it decides are pinned in each spec (factor, limits, predict
time, CV seconds, template version), so a change here that changes a value is a ``SpecMismatch`` on resume. The figure
rule the prompt shows them with is in ``harness/prompt.py`` (science-hashed).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

from bottomless.seeds import REPO_ROOT

REFERENCE = "n100"
MACHINE_ID_FILE = REPO_ROOT / "private" / "machine_id"
ENV_VAR = "BLL_MACHINE"
LIMIT_STEP = Decimal("0.1")  # a scaled limit is the N100's times the factor, rounded half to even to 0.1 s
MAX_FACTOR = 10.0  # the prompt's figures stay within the template's line width up to this factor (tested)
SCALED_LIMIT_KEYS = ("train_seconds", "predict_seconds")  # the seconds in sandbox.Limits (the rest are not times)


class MachineMismatch(RuntimeError):
    """The host is not the machine a run is for (or cannot be told apart from another): refuse to start."""


@dataclass(frozen=True)
class Profile:
    name: str
    time_factor: float  # seconds on this machine per N100 second for the same work (1.0 for the reference)
    slots: int  # harness.slots.N_SLOTS on this machine
    processor: str  # platform.processor() on this machine, exactly
    logical_cpus: int  # os.cpu_count() on this machine
    provisional: bool = False  # the factor and the slot count are not decided yet: no paid run uses the profile
    source: str = ""  # where the values come from

    @property
    def reference(self) -> bool:
        return self.name == REFERENCE

    def hardware(self) -> dict:
        return {"processor": self.processor, "logical_cpus": self.logical_cpus}


# The 285H's time factor, decided at G1 (results/decisions.md, 2026-10-14 (late night), item 9 and the correction to
# proposal 9; docs/h285-support-design.md §4): the default reading, the calibration's per-reply predict ratio at 3
# containers at once, times Run A's 6-over-3 ratio for the whole call (the median over the timing suite's steps), times
# Run B's last-hour-over-first-10-minutes predict ratio inside the container, rounded half to even to 3 decimals:
# 0.199 x 1.466 x 1.037 = 0.3025... -> 0.303. The 285H's trial loops check it against the N100 pilot's quiet attempts;
# if they do not support it, Claude proposes another reading before PREREG. The other readings are kept for that.
# Changed 2026-10-18 (the M2 configs' PR): the profile holds the grid's factor, 0.292, the researcher's decision of
# 2026-10-17 (results/decisions.md, 2026-10-17, item 1; PREREG section 5.4) after the load trial's mapping, committed
# before it ran, said stop and ask; 0.292 is the proposal stated in advance on #89, the nearest of design §4's readings
# below 0.303 (the "no hot/cool" reading: 0.199 x 1.466 = 0.2917... -> 0.292). The trial loops ran at G1's 0.303
# (``G1_FACTOR``), which their specs record, so they are labelled as run at the old factor (design §4).
FACTOR_INPUTS = {
    "predict_at_3": ("0.199", "results/machine-calibration/calib-20261010-h285/summary.md (predict, all, median)"),
    "train_at_3": ("0.177", "results/machine-calibration/calib-20261010-h285/summary.md (train R1 / recheck-2, all)"),
    "six_over_three_call": ("1.466", "results/machine-calibration/g1-timing-20261011-h285/summary.md (call, median "
                                     "over 6 steps)"),
    "six_over_three_heaviest": ("1.353", "results/machine-calibration/g1-timing-20261011-h285/summary.md (call, "
                                         "sandbox_predict_1000000)"),
    "six_over_three_inner": ("1.540", "results/machine-calibration/g1-timing-20261011-h285/summary.md (inside the "
                                      "container, median over 6 steps)"),
    "hot_over_cool": ("1.037", "results/soak/heavy-20261011-h285/summary.md (predict, inner, last 60 min / first "
                               "10 min)"),
}
FACTOR_READINGS = {  # name -> the inputs multiplied
    "default: predict at 3 x 6-over-3 (call, median) x hot/cool": ("predict_at_3", "six_over_three_call",
                                                                    "hot_over_cool"),
    "heaviest step: predict at 3 x 6-over-3 (call, heaviest) x hot/cool": ("predict_at_3", "six_over_three_heaviest",
                                                                          "hot_over_cool"),
    "inside: predict at 3 x 6-over-3 (inner, median) x hot/cool": ("predict_at_3", "six_over_three_inner",
                                                                  "hot_over_cool"),
    "no hot/cool: predict at 3 x 6-over-3 (call, median)": ("predict_at_3", "six_over_three_call"),
    "training ratio: train at 3 x 6-over-3 (call, median) x hot/cool": ("train_at_3", "six_over_three_call",
                                                                       "hot_over_cool"),
    "3 slots: predict at 3 x hot/cool": ("predict_at_3", "hot_over_cool"),
}
DEFAULT_READING = next(iter(FACTOR_READINGS))


def factor_reading(name: str = DEFAULT_READING, places: int = 3) -> tuple[Decimal, Decimal]:
    """(the exact product, the product rounded half to even to ``places`` decimals) of one reading's inputs."""
    exact = Decimal(1)
    for key in FACTOR_READINGS[name]:
        exact *= Decimal(FACTOR_INPUTS[key][0])
    return exact, exact.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN)


# G1's factor (the default reading, decided at G1): the 285H's trial loops (harness/configs/h285-trial-*.json, namespace
# pilot) ran at it, and their specs record it; it is no longer the profile's (above)
G1_FACTOR = float(factor_reading()[1])

PROFILES: dict[str, Profile] = {
    "n100": Profile("n100", 1.0, 3, "Intel64 Family 6 Model 190 Stepping 0, GenuineIntel", 4,
                    source="the reference machine: every limit and figure was set on it; processor as recorded in "
                           "results/timing/timing-20261004-sbx3-a/meta.json, 4 logical processors"),
    # decided at G1 with 6 slots: the factor assumes 6 containers at once (G1's default reading holds Run A's 6-over-3,
    # and so does the grid's 0.292), so it goes with 6 slots; at 3 slots the "3 slots" reading would apply instead.
    # The factor is the grid's 0.292 since 2026-10-18 (above); G1 had set 0.303 (G1_FACTOR)
    "h285": Profile("h285", 0.292, 6, "Intel64 Family 6 Model 197 Stepping 2, GenuineIntel", 16,
                    source="the grid's factor 0.292, the researcher's decision of 2026-10-17 (results/decisions.md, "
                           "2026-10-17, item 1; PREREG section 5.4), after the 285H's load trial; G1 had set 0.303 "
                           "(results/decisions.md, 2026-10-14 (late night), item 9 and the correction to proposal 9: "
                           "0.199 x 1.466 x 1.037 rounded to 3 decimals, design §4's default reading), at which the "
                           "trial loops ran; 6 slots, decided at G1; processor and 16 logical processors as recorded "
                           "in results/machine-calibration/calib-20261010-h285/machine.json"),
}


def profile(name: str | None) -> Profile:
    """The named profile (None: the reference); refuses an unknown name."""
    key = REFERENCE if name is None else name
    if key not in PROFILES:
        raise KeyError(f"no machine profile {key!r} (known: {sorted(PROFILES)})")
    return PROFILES[key]


def validate(p: Profile) -> None:
    if not 0.0 < p.time_factor <= MAX_FACTOR or (p.reference and p.time_factor != 1.0):
        raise ValueError(f"{p.name}: time_factor must be in (0, {MAX_FACTOR}] (1.0 for the reference), "
                         f"not {p.time_factor!r}")
    if not isinstance(p.slots, int) or p.slots < 1 or not isinstance(p.logical_cpus, int) or p.logical_cpus < 1:
        raise ValueError(f"{p.name}: slots and logical_cpus must be positive integers")


for _p in PROFILES.values():
    validate(_p)


# scaling (the values a spec pins) -----------------------------------------------------------------------------------
def spec_fields(name: str | None) -> dict:
    """What a loop spec records of its machine: nothing for the reference (its spec is the spec before profiles
    existed), else the profile's name and time factor."""
    p = profile(name)
    return {"machine": None, "machine_time_factor": None} if p.reference else \
        {"machine": p.name, "machine_time_factor": p.time_factor}


def scale_seconds(seconds: float, factor: float | None) -> float:
    """An N100 limit on the machine with ``factor``: seconds x factor on the two numbers' decimal values, rounded half
    to even to 0.1 s. None (the reference) returns ``seconds`` itself, unchanged."""
    if factor is None:
        return seconds
    d = Decimal(repr(float(seconds))) * Decimal(repr(float(factor)))
    return float(d.quantize(LIMIT_STEP, rounding=ROUND_HALF_EVEN))


def scale_predict_time(predict_time: dict, factor: float | None) -> dict:
    """The predict time rule's overhead, per-10^6-row rate and floor, each scaled (the reference: unchanged)."""
    return predict_time if factor is None else {k: scale_seconds(v, factor) for k, v in predict_time.items()}


def scale_limits(limits: dict, factor: float | None) -> dict:
    """``asdict(sandbox.Limits())`` with its seconds scaled (``SCALED_LIMIT_KEYS``); the reference: unchanged."""
    if factor is None:
        return limits
    return {k: scale_seconds(v, factor) if k in SCALED_LIMIT_KEYS else v for k, v in limits.items()}


# identity ---------------------------------------------------------------------------------------------------------
MACHINE_ID_UNREADABLE = "private/machine_id (unreadable: not UTF-8 text; write it with Set-Content -Encoding ascii)"


def declared(env: dict | None = None, path: Path = MACHINE_ID_FILE) -> tuple[str | None, str | None]:
    """(the profile name this host declares, where it was read): ``BLL_MACHINE`` if set, else the first line of
    ``private/machine_id``; (None, None) when neither says anything. A file that is not UTF-8 text (Windows
    PowerShell 5.1's ``>`` and ``Out-File`` write UTF-16) declares nothing either: (None, ``MACHINE_ID_UNREADABLE``),
    so the slot count falls back to the fewest and the host check refuses with that reason, never a traceback."""
    env = os.environ if env is None else env
    v = (env.get(ENV_VAR) or "").strip()
    if v:
        return v, ENV_VAR
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError:
        return None, None
    except ValueError:  # UnicodeDecodeError: not UTF-8 text
        return None, MACHINE_ID_UNREADABLE
    first = text.strip().splitlines()[0].strip() if text.strip() else ""
    return (first, "private/machine_id") if first else (None, None)


def host_hardware() -> dict:
    """What the host is: its processor (``platform.processor()``) and logical processor count (``os.cpu_count()``)."""
    return {"processor": platform.processor(), "logical_cpus": os.cpu_count()}


def matches(p: Profile, hardware: dict) -> bool:
    return hardware.get("processor") == p.processor and hardware.get("logical_cpus") == p.logical_cpus


def this_host() -> dict:
    """What this host declares (``declared``) and what it is (``host_hardware``)."""
    name, where = declared()
    return {"declared": name, "declared_from": where, "hardware": host_hardware()}


def check_host(name: str | None, host: dict | None = None) -> dict:
    """The host is the machine of profile ``name`` (None: the reference): it declares that profile and its hardware
    is the profile's. Returns the record a session logs; raises ``MachineMismatch`` otherwise. ``host`` (``this_host``
    by default; tests pass their own) is ``{"declared", "declared_from", "hardware"}``."""
    want = profile(name)
    h = this_host() if host is None else host
    declared_name, declared_from, hw = h.get("declared"), h.get("declared_from"), dict(h.get("hardware") or {})
    rec = {"profile": want.name, "time_factor": want.time_factor, "slots": want.slots,
           "provisional": want.provisional, "declared": declared_name, "declared_from": declared_from,
           "hardware": hw}
    if declared_name is None:
        raise MachineMismatch(f"this machine does not say which it is"
                              + (f" ({declared_from})" if declared_from else "")
                              + f": write its profile name ({' or '.join(PROFILES)}) to private/machine_id (one line) "
                                f"or set {ENV_VAR}; the run is for {want.name!r}")
    if declared_name not in PROFILES:
        raise MachineMismatch(f"this machine declares {declared_name!r} ({declared_from}), which is no machine "
                              f"profile (known: {sorted(PROFILES)})")
    if declared_name != want.name:
        raise MachineMismatch(f"the run is for machine {want.name!r}, but this machine declares {declared_name!r} "
                              f"({declared_from}); run it on the {want.name} or use a config for {declared_name!r}")
    if not matches(want, hw):
        raise MachineMismatch(f"this machine declares {declared_name!r} ({declared_from}), but its processor "
                              f"{hw.get('processor')!r} with {hw.get('logical_cpus')} logical processors is not the "
                              f"profile's ({want.processor!r}, {want.logical_cpus}); a copied private/ folder?")
    return rec


def host_machine(host: dict | None = None) -> dict:
    """The machine this host is, for a record that names its machine without a run config (the red-team) and for the
    red-team gate, which matches such records to the host (design option 9): the declared profile, or the reference
    (the N100) when the host declares nothing, as before profiles existed. ``check_host``'s checks then apply, so an
    unreadable or unknown declaration, or hardware that is not the profile's, raises ``MachineMismatch``: a 285H
    checkout without its own ``private/machine_id`` is not taken for the N100. Returns ``check_host``'s record."""
    h = this_host() if host is None else dict(host)
    name, where, hw = h.get("declared"), h.get("declared_from"), dict(h.get("hardware") or {})
    fix = (f"write its profile name ({' or '.join(PROFILES)}) to private/machine_id (one line, with "
           f"Set-Content -Encoding ascii) or set {ENV_VAR}")
    if name is None:
        if where is not None:  # a private/machine_id that is not UTF-8 text
            raise MachineMismatch(f"this machine does not say which it is ({where}): {fix}")
        if not matches(PROFILES[REFERENCE], hw):
            raise MachineMismatch(f"this machine declares no machine, and its processor {hw.get('processor')!r} with "
                                  f"{hw.get('logical_cpus')} logical processors is not the {REFERENCE}'s, so it is not "
                                  f"taken for the {REFERENCE}: {fix}")
        name = REFERENCE
        h.update(declared=name, declared_from="nothing declared: the reference")
    if name not in PROFILES:
        raise MachineMismatch(f"this machine declares {name!r} ({where}), which is no machine profile "
                              f"(known: {sorted(PROFILES)})")
    return check_host(name, h)


def host_profile(env: dict | None = None, path: Path = MACHINE_ID_FILE, hardware: dict | None = None) -> Profile | None:
    """The profile this host declares, if its hardware matches it; else None."""
    name, _ = declared(env, path)
    p = PROFILES.get(name) if name else None
    if p is None:
        return None
    return p if matches(p, host_hardware() if hardware is None else hardware) else None


def host_slots(env: dict | None = None, path: Path = MACHINE_ID_FILE, hardware: dict | None = None) -> int:
    """``harness.slots.N_SLOTS``: the declared profile's slots when the host matches it, else the fewest of any
    profile (no declaration, an unknown name, or other hardware: the safe direction)."""
    p = host_profile(env, path, hardware)
    return p.slots if p is not None else min(q.slots for q in PROFILES.values())


# the CLI ----------------------------------------------------------------------------------------------------------
def describe(name: str | None) -> dict:
    """A profile with the N100 defaults scaled by it and the prompt figures it renders."""
    from . import config, prompt
    from .sandbox import Limits

    from .rules import pred_budget_s

    p = profile(name)
    f = None if p.reference else p.time_factor
    pt = scale_predict_time(dict(config.DEFAULTS["predict_time"]), f)
    lim = scale_limits(asdict(Limits()), f)
    figures = prompt.prompt_figures(lim["train_seconds"], pt, f) if f is not None else {  # the N100's, as before
        "train": f"{lim['train_seconds']:g}", "pred_budget": str(pred_budget_s(**pt)),
        "speed": str(prompt.SPEED_REFERENCE_S)}
    return {**asdict(p), "limits": lim, "predict_time": pt,
            "cv_seconds": scale_seconds(config.DEFAULTS["cv_seconds"], f), "prompt_figures": figures}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show").add_argument("--profile", default=None)
    sub.add_parser("readings")
    sub.add_parser("host")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        print(json.dumps(describe(a.profile), indent=1))
    elif a.cmd == "readings":
        for k, (v, src) in FACTOR_INPUTS.items():
            print(f"input {k} = {v}  ({src})")
        for name in FACTOR_READINGS:
            exact, rounded = factor_reading(name)
            print(f"{name}: {exact} -> {rounded}")
    else:
        p = host_profile()
        file_name, file_from = declared({})  # what a detached run sees: it does not inherit this shell's variables
        out = {**this_host(), "matches": p.name if p else None, "slots": host_slots(),
               "file_declares": file_name if file_name else file_from}
        if (os.environ.get(ENV_VAR) or "").strip():
            out["note"] = (f"{ENV_VAR} is set in this shell and decides declared, matches and slots here; a detached "
                           f"run (bottomless.detach starts it through WMI) does not inherit it and reads only "
                           f"private/machine_id (file_declares)")
        print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
