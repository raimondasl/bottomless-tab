"""C2 through the loop runner: the seed-swap control as a host-evaluated proposer (design §6.1; definition 9).

Every proposal is ``controls.c2.C2_SOURCE`` (the bagged LightGBM with ``C2_PARAMS``) refitted with the seed of its
valid-proposal index t, ``draws.seed(key, ns, iid, d, f"c2-t{t}")``; index 0 is C2's own base model, the seed of
t = 0 (``index0``), as in ``run_c2_loop``. The proposal carries its seed (the record's ``fit_seed``, seed policy
``SEED_POLICY``), so the record's train.py run with its fit seed in a sandbox fits the same model. The host fits the
registered factory ``"c2"``: ``LGBMClassifier(random_state=seed, **C2_PARAMS)``. The proposer reads nothing: t alone
decides the seed. Acceptance is the arm's rule (``harness.rules``; greedy at full precision under F1). LightGBM is
imported with this module, so a host worker imports it before a fit starts (the time rule times the fit only, §12
A14).
"""

from __future__ import annotations

from lightgbm import LGBMClassifier

from bottomless import draws
from harness.evaluator import register_factory
from harness.proposer import ControlProposal, ProposeRequest

from .c2 import C2_PARAMS, C2_SOURCE

FACTORY = "c2"
SEED_POLICY = "c2_per_t"  # draws.seed(key, ns, iid, d, f"c2-t{t}"), whatever the loop's fit_seed_policy


def c2_factory(params: dict, seed: int):
    """The host twin of ``C2_SOURCE``'s ``fit``: no parameters, only the seed."""
    if params:
        raise ValueError(f"the C2 factory takes no parameters, not {sorted(params)}")
    return LGBMClassifier(random_state=seed, **C2_PARAMS)


register_factory(FACTORY, c2_factory)


def c2_seed(key: bytes, namespace: str, instance_id: str, d: int, t: int) -> int:
    return draws.seed(key, namespace, instance_id, d, f"c2-t{int(t)}")


class C2Proposer:
    kind = "c2"
    needs_prompt = False

    def __init__(self, key: bytes, namespace: str, instance_id: str, d: int):
        self._key, self.namespace, self.instance_id, self.d = key, namespace, instance_id, int(d)

    @classmethod
    def for_loop(cls, spec, key: bytes) -> "C2Proposer":
        return cls(key, spec.namespace, spec.instance_id, spec.draw)

    def seed(self, t: int) -> int:
        return c2_seed(self._key, self.namespace, self.instance_id, self.d, t)

    def request_parameters(self) -> dict:
        return {"kind": self.kind, "seed_policy": SEED_POLICY}

    def _proposal(self, t: int, summary: str) -> ControlProposal:
        return ControlProposal(FACTORY, {}, C2_SOURCE, summary, seed=self.seed(t), seed_policy=SEED_POLICY)

    def index0(self) -> ControlProposal:
        return self._proposal(0, "C2 base model: bagged LightGBM at the seed of t = 0")

    def propose(self, req: ProposeRequest) -> ControlProposal:
        return self._proposal(req.t_next, f"C2 seed swap: the base model refitted with the seed of t = {req.t_next}")

    def restore(self, committed: list[dict]) -> None:
        pass

    def observe(self, record: dict) -> None:
        pass
