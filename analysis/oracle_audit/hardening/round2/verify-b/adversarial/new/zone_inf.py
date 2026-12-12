"""Attack on zones(): reach = 2 a K overflows to inf, so half = log(inf) / |W| = inf and the zone of a sharp unit is the
whole [lo, hi], with n = ceil((hi - lo) |W| / unit_width) edges, allocated by np.repeat BEFORE the max_refine_points
check. Two valid cards that trigger it with an otherwise trivial posterior:
  (a) a Gaussian child with sd 1e-160 whose tanh mechanism is saturated (constant -1) over the whole window and is
      observed exactly at -1 (residual 0, contributes a constant): K = (R s + 2 a) / s^2 = inf;
  (b) a Gaussian child (sd 1) whose mlp has two identical units with v = +1e200, -1e200 (f = 0 exactly): a = 1e200,
      K = (R + 2a) = 2e200, reach = inf.
The unit's centre is far outside the window (the transition never matters), the target prior is N(0, 1) and a plain
linear child carries the information. Truth: the posterior without the inert child (closed form, linear Gaussian).
Each case runs one row, then the row inside a batch of 64 ordinary rows of a second card (to show the exception kills
the call). Memory: tracemalloc peak for the moderate-W cases, where n is large but finite."""
import math
import time
import tracemalloc
import warnings

import numpy as np
from scipy.special import ndtr

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node


def card(kind, W, centre=100.0):
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), Noise("gaussian", 1.0))]
    if kind == "tiny_sd":
        nodes.append(Node([1], Mechanism("tanh", 1, {"w": [W], "b": -W * centre}, 0.0, 1.0), Noise("gaussian", 1e-160)))
        x_inert = -1.0  # tanh saturated at -1 everywhere in the window: residual exactly 0
    elif kind == "huge_amp":
        nodes.append(Node([1], Mechanism("mlp", 1, {"W": [[W, W]], "c": [-W * centre, -W * centre], "v": [1e200, -1e200]}),
                          Noise("gaussian", 1.0)))
        x_inert = 0.0  # f = 1e200 t - 1e200 t = 0 exactly
    else:  # control: a modest sd, finite reach
        nodes.append(Node([1], Mechanism("tanh", 1, {"w": [W], "b": -W * centre}, 0.0, 1.0), Noise("gaussian", 1e-100)))
        x_inert = -1.0
    inst = Instance(f"adv-zone-{kind}", "classification", 2, nodes, 1, [0.3], [0, 2, 3])
    inst.validate()
    return inst, x_inert


def truth(x2, thr=0.3):  # z ~ N(0, 1), x2 = z + N(0, 1): posterior N(x2 / 2, 1 / 2)
    p0 = ndtr((thr - x2 / 2.0) / math.sqrt(0.5))
    return np.array([p0, 1.0 - p0])


def run(inst, X):
    t0 = time.process_time()
    tracemalloc.start()
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            P, err = Oracle(inst).class_probs(X)
        out = ("ok", P, err, [str(w.message)[:90] for w in wl])
    except Exception as e:  # noqa: BLE001
        out = ("RAISED", f"{type(e).__name__}: {str(e)[:150]}", None, None)
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    return out, peak, time.process_time() - t0


if __name__ == "__main__":
    for kind, W in (("control", 1e20), ("tiny_sd", 1e20), ("tiny_sd", 1e16), ("huge_amp", 1e20), ("huge_amp", 1e16),
                    ("tiny_sd", 3e5), ("huge_amp", 3e5), ("tiny_sd", 3e6)):
        inst, xi = card(kind, W)
        X = np.array([[0.0, 0.4, xi]])
        (status, P, err, wl), peak, sec = run(inst, X)
        if status == "ok":
            d = float(np.abs(P[0] - truth(0.4)).max())
            print(f"{kind} W={W:.0e}: one row -> P={P[0]} err={err[0]:.1e} |dP| vs closed form={d:.1e} warnings={wl}; "
                  f"peak traced memory {peak:.0f} MiB, {sec:.1f} s", flush=True)
        else:
            print(f"{kind} W={W:.0e}: one row -> {status} {P}; peak {peak:.0f} MiB, {sec:.1f} s", flush=True)
    # the same inert child in a batch: 63 ordinary rows + 1 row; is the call lost?
    inst, xi = card("tiny_sd", 1e20)
    rng = np.random.default_rng(0)
    z = rng.normal(size=64)
    X = np.column_stack([np.zeros(64), z + rng.normal(size=64), np.full(64, xi)])
    (status, P, err, wl), peak, sec = run(inst, X)
    print(f"batch of 64 rows on the tiny_sd card: {status} {P if status != 'ok' else ''}")
