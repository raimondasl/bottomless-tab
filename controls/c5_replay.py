"""Replay a short C5 loop in the sandbox and record the differences from the host (design §6.3, §9.2; pattern
``c2_replay``).

A K-attempt C5 chain (``--mix``, default "global", whose component swaps cover more of the grammar in a short loop)
runs on the host with the real adapter (``controls.c5``) and factory; each proposal's rendered train.py is then trained
and predicted in the sandbox, and the differences are recorded (tolerance 1e-6, as the C2 replay) along with the time
rule. ``--grid`` also replays every transform x features x model combination at its default parameters (48), since
the cross-platform check found recipes with power transforms or spline + pairs that differ between Windows and Linux
(``results/xplatform/xplatform-20261004/summary.md``). C5's values come from the host path; any M2 refit of a C5
proposal uses the same eval_mode as the original. Before the C5 loops, after the reference workers free the CPUs (it
takes a CPU slot):

    uv run python -m controls.c5_replay --run-id c5replay-YYYYMMDD [--K 10] [--mix global] [--grid]

Writes ``results/c5replay/<run_id>/meta.json`` (``controls.replay_common``).
"""

from __future__ import annotations

import argparse
import itertools

from bottomless.seeds import PUBLIC_TEST_KEY
from harness.proposer import ControlProposal

from . import replay_common
from .c5 import FACTORY, FEATURES, MIXES, MODELS, TRANSFORMS, C5Proposer, defaults, render

EXPERIMENT = "c5replay"


def grid() -> list[ControlProposal]:
    """Every transform x features x model combination at its default parameters."""
    out = []
    for t, f, m in itertools.product(TRANSFORMS, FEATURES, MODELS):
        cfg = {"transform": t, "features": f, "features_params": defaults(f), "model": m,
               "model_params": defaults(m)}
        out.append(ControlProposal(FACTORY, cfg, render(cfg), f"C5 grid: {t} + {f} + {m}"))
    return out


def run(run_id: str, K: int = 10, mix: str = "global", with_grid: bool = False, key: bytes = PUBLIC_TEST_KEY,
        **kw) -> dict:
    proposer = C5Proposer(key, replay_common.NAMESPACE, replay_common.instance_id(EXPERIMENT), replay_common.DRAW,
                          mix)
    return replay_common.run(EXPERIMENT, run_id, "c5", proposer, K=K, key=key, extra=grid() if with_grid else (),
                             settings={"mix": mix, "grid": with_grid}, **kw)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--mix", choices=tuple(MIXES), default="global")
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args(argv)
    print(replay_common.summary_line(run(a.run_id, a.K, a.mix, a.grid)))


if __name__ == "__main__":
    main()
