"""Replay a short C3 loop in the sandbox and compare with the host (design §6.2, §9.2; pattern ``c2_replay``).

A K-trial C3 loop (TPE by default; random search with ``--kind c3-random``) runs on the host with the real adapter
(``controls.c3``) and factory; each trial's rendered train.py is then trained and predicted in the sandbox, and the
predictions are compared (tolerance 1e-6, as the C2 replay) along with the time rule. Before the pilot, on a clean
tree, after the reference workers free the CPUs (it takes a CPU slot):

    uv run python -m controls.c3_replay --run-id c3replay-YYYYMMDD [--K 5] [--kind c3-tpe]

Writes ``results/c3replay/<run_id>/meta.json`` (``controls.replay_common``).
"""

from __future__ import annotations

import argparse

from bottomless import draws
from bottomless.seeds import PUBLIC_TEST_KEY

from . import replay_common
from .c3 import KINDS, C3Proposer

EXPERIMENT = "c3replay"


def run(run_id: str, K: int = 5, kind: str = "c3-tpe", key: bytes = PUBLIC_TEST_KEY, **kw) -> dict:
    sampler_seed = draws.seed(key, replay_common.NAMESPACE, replay_common.instance_id(EXPERIMENT), replay_common.DRAW,
                              kind)
    return replay_common.run(EXPERIMENT, run_id, kind, C3Proposer(kind, sampler_seed), K=K, key=key,
                             settings={"sampler_seed": sampler_seed}, **kw)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--kind", choices=KINDS, default="c3-tpe")
    a = ap.parse_args(argv)
    print(replay_common.summary_line(run(a.run_id, a.K, a.kind)))


if __name__ == "__main__":
    main()
