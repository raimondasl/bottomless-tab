"""Generator families for the mixed task pool (researcher decision, 2026-10-02).

Each family module exposes ``make_instance(key, instance_id) -> Instance``, deterministic from the
structure stream ``("instance", instance_id, "structure")`` (retries add ``"attempt<k>"``), and a
``DESIGN_VERSION``. The family code is ported from the generator design panel (analysis/generator_panel/);
the only change is that generator helpers come from the frozen copies in ``_common.py``.

Climb types (what closes most of the headroom; panel evidence with honest probes):
- two_step: no single model family gets most of the way; transform + interactions does.
- one_step_*: one family matching the structure closes most of it (spline, poly2 or boosting).
- borderline_two_step: not in the pool cycle (``heterogeneous``: a tuned boosting edit closes about 0.8).
"""

from __future__ import annotations

from types import ModuleType

from . import additive, heterogeneous, interactions, regime, skew_interact, warp_interact

FAMILIES: dict[str, dict] = {
    "skew_interact": {"module": skew_interact, "climb": "two_step", "source": "round3/free_design3"},
    "warp_interact": {"module": warp_interact, "climb": "two_step", "source": "round3/warp_then_interact"},
    "additive": {"module": additive, "climb": "one_step_spline", "source": "round1/additive_smooth"},
    "interactions": {"module": interactions, "climb": "one_step_poly2", "source": "round2/interactions_dense"},
    "regime": {"module": regime, "climb": "one_step_boosting", "source": "round2/regime_mixture"},
    "heterogeneous": {"module": heterogeneous, "climb": "borderline_two_step", "source": "round3/heterogeneous"},
}


def module(name: str) -> ModuleType:
    return FAMILIES[name]["module"]
