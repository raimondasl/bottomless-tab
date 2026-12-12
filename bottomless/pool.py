"""The mixed task pool: candidate index -> family -> instance (researcher decision, 2026-10-02).

Half the candidates are two-step families and half are the three approved one-step kinds (spline-,
poly2- and boosting-type), interleaved in a fixed 12-slot cycle so that every prefix of the candidate list
stays balanced. Candidate ids are opaque (``pool-007``): they never name the family, which an agent could
otherwise read as a hint. The family and design version live in the hashed card.
"""

from __future__ import annotations

from .families import FAMILIES
from .generator import UnstableInstance
from .scm import Instance

CYCLE = ("skew_interact", "additive", "warp_interact", "interactions", "skew_interact", "regime",
         "warp_interact", "additive", "skew_interact", "interactions", "warp_interact", "regime")


def family_for(index: int) -> str:
    return CYCLE[index % len(CYCLE)]


def candidate_id(index: int, prefix: str = "pool") -> str:
    return f"{prefix}-{index:03d}"


def make_candidate(key: bytes, index: int, prefix: str = "pool") -> Instance:
    fam = family_for(index)
    mod = FAMILIES[fam]["module"]
    inst = mod.make_instance(key, candidate_id(index, prefix))
    inst.family, inst.design_version = fam, str(mod.DESIGN_VERSION)
    inst.meta.update(family=fam, climb_type=FAMILIES[fam]["climb"], family_source=FAMILIES[fam]["source"],
                     pool_index=index)
    return inst


def try_make_candidate(key: bytes, index: int, prefix: str = "pool") -> tuple[Instance | None, str]:
    """(instance, "ok"), or (None, "unbuildable: <reason>") when every retry stream is unstable."""
    try:
        return make_candidate(key, index, prefix), "ok"
    except UnstableInstance as e:
        return None, f"unbuildable: {e}"
