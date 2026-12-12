"""Memory probe for the H1/H2 runner's compute phase on synthetic rows (no record is read): the interpreter with the
runner's imports (one BLAS thread, as ``python -m analysis.h1h2`` sets), then ``h1h2.six_calls`` twice (the primary
and the sensitivity reading, both results kept, as ``interim`` keeps them) at B = 20,000, ``replicate_hashes``, and
the log-link model's largest quadrature call (80 nodes, the check at NODES_MAX = 40) on 360 rows / 120 cells.

    uv run python <this> [B]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import ctypes  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from ctypes import wintypes  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetCurrentProcess.restype = wintypes.HANDLE
_k32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD)
_k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
MiB = 1024 * 1024


def mem(tag: str) -> dict:
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    _k32.K32GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    d = {"tag": tag, "private_MiB": round(c.PrivateUsage / MiB, 1), "peak_commit_MiB": round(c.PeakPagefileUsage / MiB, 1),
         "ws_MiB": round(c.WorkingSetSize / MiB, 1), "peak_ws_MiB": round(c.PeakWorkingSetSize / MiB, 1),
         "t": round(time.perf_counter() - T0, 1)}
    print(json.dumps(d), flush=True)
    return d


T0 = time.perf_counter()
mem("python only")
import numpy as np  # noqa: E402

mem("numpy")
from analysis import h1h2  # noqa: E402  (the runner's module-level imports: inference, loop_summary, mixed_model, ...)
from analysis import inference as inf  # noqa: E402
from analysis import mixed_model as mm  # noqa: E402
from harness.runner import scrub_all  # noqa: E402,F401  (loop_summary.committed imports it)

mem("runner imports")

INST = [f"pool-{i:03d}" for i in (0, 2, 3, 4, 6, 7, 8, 9, 10, 13, 29, 35)]
rng = random.Random(7)


def line(kind_label, inst, d, n, s0, T0_, V0, opt, gain, trunc=False):
    VK = V0 - gain
    TK = T0_ - (gain - opt)
    return {"run_id": "synthetic", "loop_id": f"main-{inst}-d{d}-n{n}-F1-D1-K100-{kind_label}", "namespace": "main",
            "instance_id": inst, "draw": d, "n_val": n, "arm": "F1", "proposer_label": kind_label, "disclosure": "D1",
            "K": 100, "setting_id": f"s-{kind_label}", "variant_id": f"v-{kind_label}", "machine": "h285",
            "index0_kind": "starter", "done": True, "sigma0_ll": s0, "V_0": V0, "T_0": T0_,
            "reads": [{"K": 100, "V_K": VK, "T_K": TK, "truncated": trunc}]}


luna_lines, tpe_lines = [], []
for inst in INST:
    for d in range(10):
        s0, T0_ = rng.uniform(0.2, 0.8), rng.uniform(0.35, 0.65)
        for n in (200, 2000, 20000):
            V0 = T0_ + rng.uniform(-0.05, 0.05)
            su = s0 / n ** 0.5
            luna_lines.append(line("luna-flex", inst, d, n, s0, T0_, V0, opt=su * rng.uniform(0.5, 3.0),
                                   gain=su * rng.uniform(3, 8), trunc=rng.random() < 0.03))
        V0 = T0_ + rng.uniform(-0.05, 0.05)
        su = s0 / 200 ** 0.5
        tpe_lines.append(line("c3t", inst, d, 200, s0, T0_, V0, opt=su * rng.uniform(0.3, 2.0),
                              gain=su * rng.uniform(2, 6), trunc=rng.random() < 0.03))
lines = {"luna": luna_lines, "tpe": tpe_lines}
rows = {s: h1h2.order(inf.reads(v, K=100)) for s, v in lines.items()}
mem("rows")

B = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
errors: list = []
from threadpoolctl import threadpool_limits  # noqa: E402

with threadpool_limits(limits=1):
    t = time.perf_counter()
    W = inf.weights([r["instance_id"] for r in rows["luna"][:120]], B, "probe")
    mem(f"one weights(120 units) call, kept (B x 120 float64 = {W.nbytes / MiB:.1f} MiB)")
    del W
    results = h1h2.six_calls(rows["luna"], rows["tpe"], B)
    mem(f"primary six calls done ({time.perf_counter() - t:.0f} s)")
    sens_rows = {s: h1h2.order(inf.reads(v, K=100, drop_truncated=True)) for s, v in lines.items()}
    sens = h1h2.six_calls(sens_rows["luna"], sens_rows["tpe"], B, guard=True, errors=errors)
    mem("sensitivity six calls done (both kept)")
    hashes = {"primary": h1h2.replicate_hashes(results), "sensitivity": h1h2.replicate_hashes(sens)}
    blocks = h1h2.tests_block(results), h1h2.tests_block(sens)
    mem("replicate hashes and blocks")
    print(json.dumps({t_: {m: (r.get("failed"), r.get("fit").nodes if hasattr(r.get("fit"), "nodes") else None)
                           for m, r in v.items() if m == "mixed"} for t_, v in results.items()}, default=str))
    # the log-link model's largest quadrature call: 80 nodes (the check at twice NODES_MAX = 40)
    luna = rows["luna"]
    O = np.array([r["O"] for r in luna])
    n = np.array([r["n_val"] for r in luna], float)
    model = mm._LogLink(O / O.std(), np.log(n) - np.log(n).mean(), np.zeros(O.size, np.int64),
                        [r["instance_id"] for r in luna], [r["draw"] for r in luna], True,
                        np.array([r["su"] for r in luna]) / np.exp(np.log([r["su"] for r in luna]).mean()))
    th = np.array([0.0, -0.5, 0.0, np.log(0.3), np.log(0.3)])
    for nodes in (40, 80):
        model.nll(th, nodes)
        mem(f"log-link nll at {nodes} nodes")
mem("end")
