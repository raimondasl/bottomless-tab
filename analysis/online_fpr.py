"""The secondary family's online FPR contrast: members 12-15 (online confirmation) and 16-17 (Bottomless-real's online
top-2 at n = 200) of PREREG section 3.1's table, from section 7.5's "paired difference, gated minus greedy, ... in
online FPR (P(ΔT ≤ δ | accepted) over each loop's accepted edits)" [freeze list row 87; open-items-3 item 2].

**Where this code lives.** PREREG section 1 puts this function in the "before M3" class as "a new function in
``analysis/inference.py``", and section 8 freezes that file by its sha256. Any byte added to it makes
``analysis/prereg_freeze_record.py`` refuse and its tests fail, so on 2026-11-02 the researcher approved this module
instead (as decision D did for ``analysis/post_freeze.py``). The four frozen files are unchanged; this module only
imports and calls their functions. Its commit and sha256 go in a dated decisions entry before its first use on a
confirmatory record (section 8).

**Who wrote it.** PREREG section 1 has its author read no M2 or M3 V, V′, T, label or estimand from the freeze until
it lands. It was written in a fresh session reading the repository at ``5209022`` (main before any top-2 or G2 entry),
``results/decisions.md`` being the only file under ``results/`` it opened, on synthetic fixtures only.

**What is computed** (section 3.1, members 12-15): for one top-2 gate at one n,

- *a loop's online FPR*: over its accepted edits, the share of those with a resolved label whose ΔT ≤ δ
  (``accepted_edits``, ``fpr_counts``);
- *a usable cell*: a shared (instance, draw) cell, holding the gated loop and its greedy partner, where both loops
  have at least one accepted edit with a resolved label; the shared cells left out are counted;
- *the statistic*: the mean over the usable cells of the gated loop's online FPR minus its greedy partner's
  (``contrast``), in FPR units, with section 8's two-stage bootstrap: 2,000 replicates (``inference.BOOTSTRAP``)
  from seed 20261016;
- *the claim*: nonzero, two-sided (``inference.nonzero()``), judged by BH at q = 0.1 with the rest of the secondary
  family (``inference.bh_decide``), labelled exploratory (``inference.SECONDARY``);
- *undefined replicates count against the claim*, "a replicate with no usable cell included"
  (``inference.Boot(undefined="against")``), and their share is reported.

Members 16-17 take the same function on Bottomless-real's loops at n = 200, per (dataset, draw) cell, with δ_real
(section 5.11) on the test-pool labels.

**Claude's readings.** Where PREREG's text leaves a choice open, the code makes one and says so. Each is listed here
and in the PR, for the researcher to confirm:

1. *The bootstrap's units.* Each replicate draws instances (datasets on real data) with replacement, then shared
   cells within each drawn instance, over every shared cell, usable or not. An unusable cell is drawn with no weight,
   and so is an instance whose shared cells are all unusable. The replicate's statistic is the multiplicity-weighted
   mean of the per-cell differences over the usable cells it draws. A replicate that draws no usable cell has no
   value: this is the "replicate with no usable cell" that counts against the claim. The gate evaluator's joint draw
   treats cells with no resolved edit the same way (section 7.1), and so does ``post_freeze.projection_reading`` with
   loops that have no projected edit. *Not taken:* resampling the usable cells only, under which a replicate with no
   usable cell could arise only when the full sample has none.
2. *Cells with a loop on one side only* are not shared cells. They stay out of the point and the resampling, and are
   counted (``only_gated``, ``only_greedy``), as ``inference.shared_cells`` and ``paired`` do for members 8-11.
3. *Each usable cell weighs 1.* The statistic is the plain mean of the per-cell differences, each loop's FPR being
   its own share (false / resolved). It is not pooled over edits, and not weighted by a loop's edit count.
4. *A resolved label, and ΔT ≤ δ.* An edit has a resolved label when its ``label_status`` is "resolved" and its
   ``label`` is recorded (a bool). ΔT ≤ δ is read as ``label`` false, since the harness logs the label as
   1[ΔT > δ] with the edit's own δ (definition 5; ``harness/rules.py`` ``label``; PREREG section 7.1's "exact label
   1[dT > δ]"). On real data the label is the one the real-data scoring logs with δ_real. The label is not
   recomputed from ΔT and δ. The gate evaluator's "resolved" also needs a recorded dT, which the harness writes with
   every label; the FPR needs only the label, so dT is not checked here.
5. *A loop's accepted edits* are its records with ``a`` > 0, status "valid" and ``accepted`` true, among the attempts
   made by the read at K = 100 (``loop_summary.upto``; the K column of members 12-17). That is the set
   ``loop_summary`` counts as ``n_accepted`` at that read, and on an F1 loop the gate evaluator's edit set
   (``gates.is_edit`` with the flag "accepted", which takes F1 loops only). On a K = 100 loop it is every accepted
   edit, truncated loops included.
6. *Which loops.* The caller passes done loops, as members 8-11 take them (``inference.reads``): truncated loops in,
   abandoned loops out, and an approved replacement in its abandoned loop's cell (section 9.1). A row whose
   ``done`` is there and not true is refused. A caller building rows with ``inference.reads`` reports its ``skipped``
   list beside the contrast. Section 9.4's reading without truncated loops is the caller's, made by leaving them out
   before the call. Section 9.5's reading with not-done loops at their last nested K cannot go through ``contrast``,
   which refuses those rows.
7. *One member per call.* One n and one data namespace per call (each member is one gate at one n). A different
   setting on each side, and one loop per side per cell (``inference.shared_cells``).
8. *The seed string* is 20261016 with the parts ("inference", "online-fpr", ``seed_namespace``, *``parts``)
   (``inference.weights``), for example ``20261016/inference/online-fpr/scm``.
   - ``seed_namespace`` is "scm" for Bottomless and "real" for Bottomless-real, so the two get distinct seed strings.
     Section 1 asks this of open-items item 12's pieces but does not state it for this function. It is checked
     against the rows' data namespace as the gate evaluator checks it: the SCM namespaces (``bottomless.draws``)
     take "scm", and only those do.
   - No member-specific part is added by default. Two members then draw the same instances and cells in every
     replicate only when their shared-cell lists are identical. A gated loop missing on one gate's side, with no
     approved replacement, gives that member a different draw. A caller who wants separate streams passes ``parts``.
9. *Cell order.* The shared cells are sorted by (instance, data namespace, draw) before resampling, as
   ``post_freeze.projection_reading`` orders its loops, so the replicates do not depend on the order the rows come
   in (``paired`` keeps the caller's order).
10. *No usable cell in the full sample.* There is then no point, every replicate is undefined, and p = 1: the member
    stays in the family at p = 1, as a member with no data does (section 3.1).
11. *Reported beside the contrast, descriptive:*
    - the per-cell table;
    - the left-out shared cells by reason (the gated loop has no accepted edit with a resolved label, the greedy
      loop has none, or both);
    - the one-side-only cells;
    - each side's accepted edits whose label is not resolved;
    - each side's mean online FPR over the usable cells;
    - the share of undefined replicates (``Boot.summary``).
12. *Members 16-17.* The same function, on the real online loops of a top-2 gate and the greedy Bottomless-real F1
    loops at n = 200, with ``seed_namespace`` "real". A real loop's ``instance_id`` is its dataset, so the first
    stage resamples datasets and the second (dataset, draw) cells.
13. *The sign and the test.* The difference is gated minus greedy, so a negative value means the gate promotes fewer
    false edits. The two-sided p is min(1, 2 × the smaller one-sided p) on the B replicates (``Boot.p``), with
    undefined replicates in both tails.

A library: nothing here reads a file, and nothing reads the master seed, ``private/`` or a key. The tests use
hand-built rows and records only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from analysis import inference as inf
from analysis import loop_summary as ls
from bottomless.draws import NAMESPACES as SCM_DATA_NAMESPACES

K_READ = 100  # members 12-17: K = 100 (section 3.1's table)
RESOLVED = "resolved"  # harness/loopscore.py: a label taken on its label rows
STREAM = "online-fpr"  # this function's part of the seed string (reading 8)
SEED_NAMESPACES = ("scm", "real")
COUNT_KEYS = ("n_accepted", "n_resolved", "n_false")  # per loop, from ``fpr_counts``
STATISTIC = ("for one top-2 gate at one n, the mean over the usable shared (instance, draw) cells of the gated loop's "
             "online FPR minus its greedy partner's, in FPR units; a loop's online FPR is the share of its accepted "
             "edits with a resolved label whose ΔT ≤ δ, and a shared cell is usable when both its loops have at least "
             "one such edit (PREREG section 3.1, members 12-17)")


# a loop's online FPR --------------------------------------------------------------------------------------------------
def accepted_edits(records: Sequence[Mapping], K: int = K_READ) -> list[Mapping]:
    """A loop's accepted edits by its read at K (reading 5), from its proposal records, sorted by ``a`` first (as
    ``loop_summary`` and ``harness.rules.read_at_K`` sort them) and starting at index 0: the records of the attempts
    made by that read (``loop_summary.upto``) with ``a`` > 0, status "valid" and ``accepted`` true."""
    recs = sorted(records, key=lambda r: r["a"])
    if not recs:
        return []
    if recs[0].get("a") != 0:
        raise ValueError("the records do not start with index 0")
    return [r for r in ls.upto(recs, K)
            if r.get("a", 0) > 0 and r.get("status") == "valid" and r.get("accepted") is True]


def fpr_counts(edits: Iterable[Mapping]) -> dict:
    """One loop's online FPR over its accepted edits (``accepted_edits``): ``n_accepted``, ``n_resolved`` (those with a
    resolved label: ``label_status`` "resolved" and a recorded bool ``label``; reading 4), ``n_unresolved``, and
    ``n_false`` (resolved, with ΔT ≤ δ: ``label`` false); ``fpr`` is n_false / n_resolved, or None with no resolved
    edit. A resolved label that is not a bool is refused."""
    n = res = false = 0
    for e in edits:
        n += 1
        lab = e.get("label")
        if e.get("label_status") != RESOLVED or lab is None:
            continue
        if not isinstance(lab, (bool, np.bool_)):
            raise ValueError(f"a resolved label is a bool, not {lab!r}")
        res += 1
        false += not bool(lab)
    return {"n_accepted": n, "n_resolved": res, "n_unresolved": n - res, "n_false": false,
            "fpr": false / res if res else None}


def loop_row(row: Mapping, records: Sequence[Mapping], K: int = K_READ) -> dict:
    """A per-loop row for ``contrast``: the loop's row (its cell and setting, as ``inference.reads`` gives them) with
    ``fpr_counts`` of its accepted edits by the read at K added. A row read at another K is refused."""
    if row.get("K") is not None and row["K"] != K:
        raise ValueError(f"a row read at K = {row['K']} with the accepted edits at K = {K}")
    return {**row, **fpr_counts(accepted_edits(records, K))}


def _plain(v):
    """A numpy scalar as its plain Python value (``.item()``), so that ``summary`` stays JSON-safe."""
    return v.item() if isinstance(v, np.generic) else v


def _counts(r: Mapping, side: str) -> tuple[int, int, int]:
    if "done" in r and not bool(r["done"]):
        raise ValueError(f"{side}: a loop that is not done ({r.get('loop_id')}, done = {r['done']!r}); reading 6")
    vals = []
    for k in COUNT_KEYS:
        v = r.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
            raise ValueError(f"{side}: {k} is a count, not {v!r} ({r.get('loop_id')}); see fpr_counts")
        vals.append(int(v))
    acc, res, false = vals
    if not false <= res <= acc:
        raise ValueError(f"{side}: counts need n_false <= n_resolved <= n_accepted, not {vals} ({r.get('loop_id')})")
    return acc, res, false


def _side(r: Mapping, side: str) -> dict:
    acc, res, false = _counts(r, side)
    return {"loop_id": _plain(r.get("loop_id")), "n_accepted": acc, "n_resolved": res, "n_false": false,
            "fpr": false / res if res else None}


# the contrast ---------------------------------------------------------------------------------------------------------
def contrast(rs_gated: Sequence[Mapping], rs_greedy: Sequence[Mapping], *, seed_namespace: str,
             B: int = inf.BOOTSTRAP, parts: Sequence = ()) -> dict:
    """One member's online FPR contrast (module docstring; members 12-17): the gated loops of one top-2 gate and their
    greedy partners, at one n, one row per loop with its cell (``namespace``, ``instance_id``, ``draw``, ``n_val``),
    its setting (``inference.arm_of``), its read ``K`` and ``fpr_counts``' counts (``loop_row``). Both sides' rows must
    be reads at K = 100 (``inference.require_setting``): a row read at another K, or with no ``K``, is refused.
    ``parts`` are extra seed-string parts (reading 8), a sequence such as a tuple or a list; a ``str`` or ``bytes`` is
    refused.

    Returns the evidence ``contrast`` (an ``inference.Boot``: the point, None without a usable cell, and B replicates,
    NaN where a replicate draws no usable cell, counting against the claim), the claim (``inference.nonzero()``), the
    role (``inference.SECONDARY``), the counts of cells used and left out, the per-cell table ``cells`` (in the
    resampling's order), the seed string, and ``_W``, the replicates' multiplicities of every shared cell."""
    if seed_namespace not in SEED_NAMESPACES:
        raise ValueError(f"seed_namespace is one of {SEED_NAMESPACES}, not {seed_namespace!r}")
    if isinstance(parts, (str, bytes)):
        raise ValueError(f"parts is a sequence of seed-string parts, not a {type(parts).__name__} ({parts!r})")
    rs_gated, rs_greedy = list(rs_gated), list(rs_greedy)
    inf.require_setting(rs_gated, "online_fpr.contrast (gated side)", K=K_READ)
    inf.require_setting(rs_greedy, "online_fpr.contrast (greedy side)", K=K_READ)
    for side, rs in (("gated", rs_gated), ("greedy", rs_greedy)):
        for r in rs:
            _counts(r, side)
    rows = rs_gated + rs_greedy
    ns_val = sorted({r["n_val"] for r in rows})
    if len(ns_val) > 1:
        raise ValueError(f"one member is one n, not n = {ns_val}")
    namespaces = sorted({str(r.get("namespace")) for r in rows})
    if len(namespaces) > 1:
        raise ValueError(f"one member takes one data namespace, not {namespaces}")
    if namespaces and (namespaces[0] in SCM_DATA_NAMESPACES) != (seed_namespace == "scm"):
        raise ValueError(f"data namespace {namespaces[0]!r} under seed namespace {seed_namespace!r} (the SCM data "
                         f"namespaces {SCM_DATA_NAMESPACES} take 'scm' and only those do)")
    if rs_gated and rs_greedy and inf.arm_of(rs_gated[0]) == inf.arm_of(rs_greedy[0]):
        raise ValueError(f"the gated and greedy sides are the same setting, {inf.arm_of(rs_gated[0])}")
    sa, sb, only_a, only_b = inf.shared_cells(rs_gated, rs_greedy)
    order = sorted(range(len(sa)), key=lambda i: (str(sa[i]["instance_id"]), str(sa[i].get("namespace")),
                                                  int(sa[i]["draw"])))
    cells = []
    for i in order:
        ga, gr = _side(sa[i], "gated"), _side(sb[i], "greedy")
        usable = ga["fpr"] is not None and gr["fpr"] is not None
        cells.append({"namespace": _plain(sa[i].get("namespace")), "instance_id": _plain(sa[i]["instance_id"]),
                      "draw": int(sa[i]["draw"]), "n_val": _plain(sa[i]["n_val"]), "gated": ga, "greedy": gr,
                      "usable": usable, "d": ga["fpr"] - gr["fpr"] if usable else None})
    use = np.array([c["usable"] for c in cells], bool)
    d = np.array([c["d"] if c["usable"] else 0.0 for c in cells], np.float64)
    if cells:
        u, inst = inf.units(cells, "cell")
        W = inf.weights(inst, B, STREAM, seed_namespace, *parts)[:, u]
    else:
        inst, W = [], np.zeros((B, 0))
    reps = inf._wmean(W * use, d)  # NaN where a replicate draws no usable cell
    point = float(d[use].mean()) if use.any() else None
    none_a = [not c["usable"] and c["gated"]["fpr"] is None for c in cells]
    none_b = [not c["usable"] and c["greedy"]["fpr"] is None for c in cells]
    return {"role": inf.SECONDARY, "claim": inf.nonzero(), "statistic": STATISTIC, "seed_namespace": seed_namespace,
            "seed_string": "/".join(str(p) for p in (inf.SEED, "inference", STREAM, seed_namespace, *parts)),
            "B": int(B), "n_val": _plain(ns_val[0]) if ns_val else None,
            "shared_cells": len(cells), "usable_cells": int(use.sum()),
            "left_out": {"total": int((~use).sum()),
                         "gated_none": sum(a and not b for a, b in zip(none_a, none_b)),
                         "greedy_none": sum(b and not a for a, b in zip(none_a, none_b)),
                         "both_none": sum(a and b for a, b in zip(none_a, none_b))},
            "only_gated": only_a, "only_greedy": only_b,
            "instances": len(set(inst)), "instances_usable": len({c["instance_id"] for c in cells if c["usable"]}),
            "unresolved": {s: sum(c[s]["n_accepted"] - c[s]["n_resolved"] for c in cells)
                           for s in ("gated", "greedy")},
            "mean_fpr": {s: float(np.mean([c[s]["fpr"] for c in cells if c["usable"]])) if use.any() else None
                         for s in ("gated", "greedy")},
            "cells": cells,
            "contrast": inf.Boot(point, reps, undefined="against"), "_W": W}


def summary(res: Mapping, alpha: float = inf.ALPHA) -> dict:
    """``contrast``'s result as JSON-safe values: the claim as a dict, the evidence as ``Boot.summary`` (point,
    intervals, p, the undefined replicates and their share), without ``_W``."""
    out = {k: v for k, v in res.items() if k not in ("claim", "contrast", "_W")}
    return {**out, "claim": dict(res["claim"].__dict__), "contrast": res["contrast"].summary(res["claim"], alpha)}
