r"""The kept controls' loop folders on the 285H's archive drive, and their presence check (results/decisions.md,
2026-11-09 (afternoon), approved items 1(c) and 2).

    uv run python -m analysis.disk_links plan --run <run_id> --config <cfg> [--only-file <list>]
        [--started-file <list>]... [--max-part-gb G]
    uv run python -m analysis.disk_links link --dest <dir> --run <run_id> --part K [--raw results/raw]
    uv run python -m analysis.disk_links guard --dest <dir> --run <run_id> [--part K] [--raw results/raw]
    uv run python -m analysis.disk_links guard --dest <dir> --all [--raw results/raw]

``<dir>`` is the drive's archive folder, the one ``analysis.disk_archive init`` marked with ``VOLUME.json``. Each
control loop of a linked part that has not started gets a directory junction at ``<raw>/loops/<run>/loops/<loop_id>``
pointing to an empty folder ``<dir>\live\<run>\loops\<loop_id>`` on the drive. ``Loop.run`` starts in an existing
empty folder (``harness/loop.py``: ``mkdir(exist_ok=True)``, then spec.json is written when absent), and every loop
write goes through the loop's own ``tmp`` folder, inside the junction, so on the drive's volume. The run-level files
(ledger, events, status, the run's tmp) stay on C:.

**Each part's runbook** (each part file's header gives it with the part's own arguments), on the 285H with the drive
attached, each step only after the one before printed its ``ok:`` line:

1. ``guard --dest <dir> --run <run>``;
2. ``link --dest <dir> --run <run> --part K``;
3. ``guard --dest <dir> --run <run> --part K``;
4. the runner with ``--config <cfg> --run-id <run> --only-file harness/configs/disk-links/<run>-part<K>.txt``.

Parts are linked one at a time, just before they run, so an empty linked folder (which ``analysis/h1h2_check.py``
reads as an unreadable loop) exists only for the part about to run. Parts of different control runs should not run
at once: step 3 counts the other live control runners' projections against the drive's free space, but nothing pauses
a run as the drive fills.

**plan** (the N100; reads committed files only, never ``results/raw``). The registry
``harness/configs/disk-links/<run>.json`` lists exactly the loops that will be linked: the config's selection (all
its loops in the config's order, or those of ``--only-file`` in that list's own order, which ``RunConfig.select`` and
the runner keep) minus every loop named by a ``--started-file`` (the committed session lists of loops already run on
C:). Every input must be a file tracked by git and unchanged from HEAD (``FAIL: inputs``), every loop must be a control
(``config.CONTROL_KINDS``; ``FAIL: not controls``: the paid records stay on internal storage, approved item 1(b)), and
an id the config does not have is ``FAIL: selection``. Each loop's target is ``live/<run>/loops/<loop_id>`` below
``<dir>``.

The registry also fixes the split into ``--only-file`` lists ``harness/configs/disk-links/<run>-part<k>.txt``: the
runner's start check reads C:'s free space (``harness/runner.py``, ``Session._disk_check``: the session's
projection + the other live runners' + the 30 GB floor) even though these loops write to the drive, so each part's
projection is at most ``--max-part-gb`` (default 100). The projection is the runner's own ``projected_bytes``, for a
loop not yet started (``Session._remaining`` on a loop with no records: max_attempts + 1 attempts and K valid
proposals left), on the run's stream layout and each instance card's ``n_classes`` (``runner.CardData``, built
without the master key). The parts are contiguous in the registry's order: the fewest parts the cap allows (one loop
over the cap is ``FAIL: part size``), with the largest part as small as that count allows. The figures are design
data (projections, not outcomes) and go in the registry and the part files' headers. An existing output that would
change, or a part file the new plan does not write, is ``FAIL: outputs``: a registry the 285H may have linked by
is never rewritten silently, and nothing is deleted. The outputs carry no time stamp, so the same inputs give the
same bytes.

**The registries** link and guard read must be committed: the registry JSON and every part file it names tracked by
git and unchanged from HEAD (the hook plan uses for its inputs), its inputs' and part files' sha256 as recorded, its
structure intact, and each part file's loop list its part's loops (``FAIL: registry`` otherwise). The registry folder
must hold exactly the registries of ``EXPECTED_RUNS`` (``FAIL: registry`` when one is missing or an extra one
appears), checked by ``guard --all`` and by the space check.

**link --part K** (the 285H). Refuses unless: ``<dir>\VOLUME.json`` is valid (``FAIL: marker``); ``<dir>`` is on an
NTFS volume other than the raw root's (``disk_archive.check_volumes``: ``not NTFS``, ``same volume``, ``volume``);
the registry is intact (``FAIL: registry``, above) and K is one of its parts (``FAIL: arguments``); ``<raw>/loops``
is a real folder and ``<run>``, ``<run>/loops`` are real folders when present (``FAIL: raw tree``); and no runner,
loop or detached job is live on this machine, or its state cannot be read (``disk_archive.live_reason``, fail closed:
``FAIL: live runner``).
It then checks the whole run as ``guard --part K`` does (below), except that a loop of part K with no path on C: is a
loop to link: its drive folder must be absent, empty, or hold only a correct ``LIVE.json`` (a resumed link); anything
else is ``FAIL: dest tree``. Loops of other parts are checked, never made.

Only then, with the liveness check passed once more: the run's first link writes the started record (below); then,
for each loop to link, link makes the drive folder, writes ``LIVE.json`` (``{"run_id", "loop_id", "volume_uuid"}``,
the volume_uuid from VOLUME.json; created exclusively, fsynced) unless the resumed folder already holds it, and makes
the junction with ``cmd /c mklink /J`` to the volume GUID path of that folder (``\\?\Volume{GUID}\...``, so a changed
drive letter does not break it; ``_winapi``'s ``CreateJunction`` makes a broken junction for such a target). A path
holding a character cmd would interpret or split on (``& | < > ^ % ! "``, ``, ; =``, tab, newline) is
``FAIL: unsafe path``, before anything is made; a failed mklink, or a junction that does not then check correct, is
``FAIL: link``. It ends with ``guard --part K``'s presence check. Link is idempotent and resumable, and it never
deletes, moves or rewrites anything: it only makes folders, LIVE.json files, the started record and junctions.

**The started record.** A run's first link (no record yet, and no reparse point among the direct children of
``<raw>/loops/<run>/loops``) writes ``<raw>/archive/disk_links-<run>-started.json``
(``{"version", "run_id", "started", "written_utc"}``; created exclusively with ``O_EXCL``, fsynced, never rewritten):
``started`` lists the registry loops that are then real folders on C: holding spec.json, the loops started on C:
before linking. Later links read it and never rewrite it. A record that is not a regular file, is malformed, or names
a loop the registry does not have is ``FAIL: raw tree``. A record that appears while a link is about to write it is
``FAIL: live runner`` (another link). With no record but a junction already in the run (the record lost), the guard
accepts no real folder and link writes no record.

**guard** (the 285H, before every launch and before every reader of these runs). ``FAIL`` unless, beside the marker,
volume, registry and raw-tree checks above, every registry loop's path under ``<raw>/loops/<run>/loops``, judged by
lstat, is one of:

- a junction (a symlink or other reparse point is ``FAIL: wrong target``) whose ``os.readlink`` equals the GUID path
  of ``<dir>\live\<run>\loops\<loop_id>`` (``FAIL: wrong target``), whose target exists (``FAIL: dangling``) and
  holds a LIVE.json naming this run, this loop and VOLUME.json's volume_uuid (``FAIL: live marker``), and whose
  ``st_dev`` is ``<dir>``'s (``FAIL: wrong device``);
- a real folder on C: of a loop started before linking: one the started record lists or, while the run has no record
  and no junction (before its first link), any real folder; it must hold spec.json, and its drive folder must not
  exist. A real folder whose drive folder exists, or without spec.json, is ``FAIL: replaced`` (a junction replaced
  by a real folder); any other real folder is ``FAIL: unlinked start`` (a loop started on C: after the run's first
  link: its part was launched without its link);
- no path at all ("absent"), only for a loop of a part not yet linked: no loop of that part has a junction on C: or
  a folder on the drive. With ``--part K``, a loop of part K with no path is ``FAIL: missing``, and so is any loop
  with no path whose part is linked.

So before the first link the guard without ``--part`` passes, and ``--part K`` fails as missing until part K is
linked. No other junction or reparse point may sit under ``<raw>/loops/<run>/loops`` (``FAIL: unregistered
junction``: its direct children are judged by lstat, never followed), and ``<dir>\live\<run>\loops`` may hold no
entry the registry does not list (``FAIL: dest tree``). The check compares against the committed registry, never
against what ``results/raw`` happens to hold: a glob or walk silently skips a dangling junction.

With ``--part K``, and only then, the drive's free space must cover the part's projection in the registry, plus the
``projected_remaining_gb`` of every live runner of a registry run (this run's included), plus 30 GB
(``FAIL: dest space``). Each registry run's ``<raw>/loops/<run>/status.json`` is read as
``runner.Session._disk_check`` reads it (``records.read_json``; ``records.process_alive`` on its pid and creation
time; ``runner.projected_remaining_gb``), except that a status.json that cannot be read, or a live runner's figure
that cannot be read, is ``FAIL: dest space`` (fail closed) where the runner skips it. There is no other way to query
the drive's free space (an arbitrary figure would make the guard a bisection oracle on it, a blinding channel).

``--all`` checks every registry (exactly ``EXPECTED_RUNS``), without a space check, as the guard without ``--part``
does, for the readers. It also fails if any direct child of ``<raw>/loops/<run>/loops`` of a run with no registry
(the paid runs, which stay on C:, approved item 1(b)) is a reparse point (``FAIL: unregistered junction``; such a
run folder or loops folder that is itself one is ``FAIL: raw tree``), judged by lstat, never followed.

**Output contract** (approved item 2, outcome blinding; as ``analysis.disk_archive``). Every command prints exactly
one line and nothing on stderr: one of ``OK_LINES``, ``FAIL: <rule>`` with a rule from ``FAIL_RULES``, or
``FAIL: error <ExceptionClassName>``. No path, count, loop id, size or free-space figure is printed; the free space
is read only to compare it, and never logged. Details (which rule, which loop, tracebacks, stray output) go to
``<raw>/archive/disk_links.log`` (link and guard, when the raw root exists) or to ``bll-disk-links.log`` in the
system temp folder (plan, which never touches ``results/raw``). The exit code is 0 for ok and 1 for FAIL. Argument
errors print ``FAIL: arguments``; there is no ``--help``, so this docstring is the help.

**What this does not protect.** The drive holds the only copy of every control record written there (approved: no
backup). Never run ``robocopy /MIR`` or ``/PURGE`` onto ``results/raw`` (a purge deletes through a junction, even
with ``/XJ``), and never delete a path that runs through a junction (only the last component is checked). The guard
sees only this machine and the committed registries. Before a run's first link, a loop started on C: without linking
cannot be told from one started before the plan, so the first link records it as started; from that link on, a loop
started on C: without its part's link fails ``unlinked start`` at every guard. The readers do not call the guard:
run ``guard --all`` right before every reading.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import NamedTuple

from analysis import disk_archive as da
from bottomless.seeds import REPO_ROOT
from harness import records

DEFAULT_RAW = REPO_ROOT / "results" / "raw"
REGISTRY_DIR = REPO_ROOT / "harness" / "configs" / "disk-links"  # tests point it at their own folder
REGISTRY_REL = "harness/configs/disk-links"  # how the part files name themselves for the runner's --only-file
# the control runs with a registry (results/decisions.md, 2026-11-09 (afternoon), item 1(c)); tests replace it
EXPECTED_RUNS: tuple[str, ...] = ("m2-controls", "m2-controls-c3r-2k-20k", "m2-c5-f0f3", "m2-c5-mixes")
LIVE = "live"
LIVE_MARKER = "LIVE.json"
LOG = "disk_links.log"
TEMP_LOG = "bll-disk-links.log"
FALLBACK_LOG_DIR: Path | None = None  # None: the system temp folder; tests point it at their own folder
VERSION = 1
GB = 1e9
FLOOR_GB = 30.0  # harness/runner.py DISK_FLOOR_GB (a test checks they agree)
DEFAULT_MAX_PART_GB = 100.0
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")  # harness/runner.py RUN_ID_RE (a test checks)
LOOP_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,200}")  # used with fullmatch only
UNSAFE_RE = re.compile(r'[&|<>^%!"\r\n\t,;=]')  # characters cmd.exe would interpret or split on (mklink's line)
LIVE_KEYS = ("run_id", "loop_id", "volume_uuid")
STARTED_KEYS = ("version", "run_id", "started", "written_utc")
SPEC = "spec.json"

OK_PLAN = "ok: plan written"
OK_LINK = "ok: links in place"
OK_GUARD = "ok: links present"
OK_GUARD_ALL = "ok: all registered links present"
OK_LINES = (OK_PLAN, OK_LINK, OK_GUARD, OK_GUARD_ALL)
FAIL_RULES = ("arguments", "inputs", "selection", "not controls", "part size", "outputs", "registry", "raw tree",
              "marker", "not NTFS", "same volume", "volume", "live runner", "dest tree", "unsafe path", "link",
              "missing", "replaced", "unlinked start", "wrong target", "dangling", "live marker", "wrong device",
              "unregistered junction", "dest space")


class Fail(Exception):
    """A refusal with a fixed rule (``FAIL_RULES``); ``detail`` goes to the log, never to the output."""

    def __init__(self, rule: str, detail: str | None = None):
        if rule not in FAIL_RULES:
            raise ValueError(f"unknown rule {rule!r}")
        super().__init__(rule)
        self.rule, self.detail = rule, detail


# hooks tests replace (one volume on the N100) ----------------------------------------------------------------------
def check_volumes(dest: Path, raw: Path) -> str | None:
    """``disk_archive.check_volumes``: None if ``dest`` is on an NTFS volume other than ``raw``'s, else the rule."""
    return da.check_volumes(dest, raw)


def junction_base(dest: Path) -> str:
    r"""The volume GUID path of ``dest``'s real path, e.g. ``\\?\Volume{...}\bll-archive``: the junctions' target
    prefix, which survives a changed drive letter."""
    if sys.platform != "win32":
        raise OSError("junctions are made on Windows only")
    root = da._volume_root(dest)
    guid = da._volume_guid(root)
    real = da._real_path(dest)
    if not guid or not real.casefold().startswith(root.casefold()):
        raise OSError("the destination is not below its volume's mount point")
    rel = real[len(root):].strip("\\")
    return guid.rstrip("\\") + ("\\" + rel if rel else "")


def _st_dev(p: Path) -> int:
    return os.stat(p).st_dev  # follows a junction: its target's volume


def _free_bytes(p: Path) -> int:
    """The drive's free space, for the ``dest space`` comparison only: never printed or logged (blinding)."""
    return da._free_bytes(p)


def _committed(paths: list[Path]) -> bool:
    """Every path is tracked by git in this checkout and unchanged from HEAD (staged or not)."""
    rels = []
    for p in paths:
        try:
            rels.append(Path(p).resolve().relative_to(REPO_ROOT).as_posix())
        except ValueError:
            return False
    git = ["git", "-C", str(REPO_ROOT)]
    tracked = subprocess.run(git + ["ls-files", "--error-unmatch", "--", *rels], capture_output=True,
                             stdin=subprocess.DEVNULL, timeout=120)
    same = subprocess.run(git + ["diff", "--quiet", "HEAD", "--", *rels], capture_output=True,
                          stdin=subprocess.DEVNULL, timeout=120)
    return tracked.returncode == 0 and same.returncode == 0


def make_junction(link: Path, target: str) -> None:
    """``cmd /c mklink /J <link> <target>``, its output captured (never printed)."""
    for s in (str(link), target):
        if UNSAFE_RE.search(s):
            raise Fail("unsafe path")
    cmd = os.environ.get("ComSpec") or "cmd.exe"
    r = subprocess.run([cmd, "/d", "/c", "mklink", "/J", str(link), target], capture_output=True,
                       stdin=subprocess.DEVNULL, timeout=120)
    if r.returncode != 0:
        msg = (r.stdout + r.stderr).decode("utf-8", errors="replace").strip()
        raise Fail("link", f"mklink exit {r.returncode}: {msg}")


# small helpers -----------------------------------------------------------------------------------------------------
def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _norm(s: str) -> str:
    """A junction target for comparison: ``\\??\\`` as ``\\\\?\\``, a ``\\\\?\\`` before a drive letter dropped,
    no trailing separator, casefolded (NTFS names are case-insensitive)."""
    s = str(s).replace("/", "\\")
    if s.startswith("\\??\\"):
        s = "\\\\?\\" + s[4:]
    if s.startswith("\\\\?\\") and len(s) > 5 and s[4].isalpha() and s[5] == ":":
        s = s[4:]
    return s.rstrip("\\").casefold()


def _target(base: str, run: str, loop: str) -> str:
    return "\\".join((base.rstrip("\\"), LIVE, run, "loops", loop))


def _rel_target(run: str, loop: str) -> str:
    return f"{LIVE}/{run}/loops/{loop}"


def _input_rel(p: Path) -> str:
    """How the registry names an input: repo-relative (posix) when inside the checkout, else absolute (tests)."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(Path(p).resolve())


def _input_path(text: str) -> Path:
    p = Path(text)
    return p if p.is_absolute() else REPO_ROOT / p


def _real_dir_or_absent(p: Path) -> bool:
    return not os.path.lexists(p) or da._real_dir(p)


def _selection(path: Path) -> list[str]:
    from harness import config as hc

    return hc.read_selection(path)


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _create_exclusive(p: Path, body: bytes) -> None:
    """Create ``p`` with ``O_EXCL`` (``FileExistsError`` if it exists), write ``body`` and fsync it."""
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "wb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())


# plan -------------------------------------------------------------------------------------------------------------
def fresh_remaining(spec) -> tuple[int, int]:
    """``runner.Session._remaining`` for a loop with no records: (max_attempts + 1, K) (a test checks they agree)."""
    return max(spec.max_attempts + 1, 0), max(spec.K, 0)


def _greedy(sizes: list[int], cap: int) -> list[list[int]]:
    parts: list[list[int]] = []
    cur: list[int] = []
    tot = 0
    for i, b in enumerate(sizes):
        if cur and tot + b > cap:
            parts.append(cur)
            cur, tot = [], 0
        cur.append(i)
        tot += b
    if cur:
        parts.append(cur)
    return parts


def split(sizes: list[int], cap: int) -> list[list[int]]:
    """Contiguous parts, each at most ``cap``: the fewest the cap allows (greedy is optimal for that), then the
    smallest cap that keeps that count (binary search), so the largest part is as small as the count allows."""
    if not sizes:
        return []
    if max(sizes) > cap:
        raise Fail("part size")
    k = len(_greedy(sizes, cap))
    lo, hi = max(max(sizes), -(-sum(sizes) // k)), cap
    while lo < hi:
        mid = (lo + hi) // 2
        if len(_greedy(sizes, mid)) <= k:
            hi = mid
        else:
            lo = mid + 1
    return _greedy(sizes, lo)


def _part_text(run: str, k: int, n: int, ids: list[str], gb: float, cfg_rel: str) -> str:
    cli = "uv run python -m analysis.disk_links"
    dest = "<the drive's archive folder>"
    head = [
        f"# Part {k} of {n} of run {run}, whose loops write to the archive drive through junctions",
        "# (results/decisions.md, 2026-11-09 (afternoon), item 1(c)): a contiguous slice of the registry's loops, in",
        f"# the run's selection order, projected {gb:.1f} GB by harness/runner.py projected_bytes (loops not yet",
        "# started), at most the plan's cap. Written by `uv run python -m analysis.disk_links plan` from committed",
        f"# files only; the registry is {REGISTRY_REL}/{run}.json.",
        "# On the 285H, with the drive attached, in this order, each step only after the one before printed its",
        "# \"ok:\" line (link refuses while any runner, loop or detached job is live on this machine):",
        f"#   1. {cli} guard --dest {dest} --run {run}",
        f"#   2. {cli} link --dest {dest} --run {run} --part {k}",
        f"#   3. {cli} guard --dest {dest} --run {run} --part {k}",
        f"#   4. the runner, with --config {cfg_rel} --run-id {run}",
        f"#      --only-file {REGISTRY_REL}/{run}-part{k}.txt",
        "# Do not run parts of different control runs at once: step 3 counts the other live control runners'",
        "# projections against the drive's free space, but nothing pauses a run as the drive fills.",
    ]
    return "\n".join(head + ids) + "\n"


def _plan(a) -> str:
    if not RUN_ID_RE.match(a.run):
        raise Fail("arguments")
    from harness import config as hc
    from harness import runner

    cfg_path = _input_path(a.config)
    only_path = _input_path(a.only_file) if a.only_file is not None else None
    started = [_input_path(p) for p in (a.started_file or [])]
    inputs = [cfg_path] + ([only_path] if only_path is not None else []) + started
    if not all(p.is_file() for p in inputs):
        raise Fail("inputs", "an input is not a file")
    if len({str(p.resolve()).casefold() for p in inputs}) != len(inputs):
        raise Fail("inputs", "an input is named twice")
    if not _committed(inputs):
        raise Fail("inputs", "an input is not committed, or differs from HEAD")
    try:
        cfg = hc.load_config(cfg_path)
    except hc.ConfigError:
        raise Fail("inputs", traceback.format_exc()) from None
    if cfg.has_real_data():
        raise Fail("inputs", "a Bottomless-real config")
    try:
        sel = cfg.select(_selection(only_path) if only_path is not None else None)
        done: set[str] = set()
        for p in started:
            ids = _selection(p)
            cfg.select(ids)  # an id the config does not have is refused
            done.update(ids)
    except hc.ConfigError:
        raise Fail("selection", traceback.format_exc()) from None
    loops = [s for s in sel if s.loop_id not in done]
    if not loops:
        raise Fail("selection", "no loop left to link")
    if any(s.proposer.kind not in hc.CONTROL_KINDS for s in loops):
        raise Fail("not controls")
    if any(not LOOP_ID_RE.fullmatch(s.loop_id) for s in loops):
        raise Fail("selection", "a loop id the registry cannot hold")
    data = runner.CardData(key=b"")  # the cards and the layout only: the master key is never read
    try:
        n_classes = {iid: data.instance(iid).n_classes for iid in sorted({s.instance_id for s in loops})}
    except (OSError, ValueError, KeyError, runner.RunRefused):
        raise Fail("inputs", traceback.format_exc()) from None
    sizes = [int(runner.projected_bytes(s, *fresh_remaining(s), data.layout, n_classes[s.instance_id]))
             for s in loops]
    cap = int(a.max_part_gb * GB)
    parts = split(sizes, cap)

    out_dir = Path(REGISTRY_DIR)
    cfg_rel = _input_rel(cfg_path)
    files: dict[str, bytes] = {}
    part_of: dict[int, int] = {}
    part_recs = []
    for k, idx in enumerate(parts, start=1):
        ids = [loops[i].loop_id for i in idx]
        b = sum(sizes[i] for i in idx)
        name = f"{a.run}-part{k}.txt"
        text = _part_text(a.run, k, len(parts), ids, b / GB, cfg_rel).encode("utf-8")
        files[name] = text
        part_recs.append({"part": k, "file": name, "sha256": hashlib.sha256(text).hexdigest(), "n_loops": len(ids),
                          "projected_bytes": b, "projected_gb": round(b / GB, 3)})
        for i in idx:
            part_of[i] = k
    reg = {
        "what": ("The control loops of this run that write to the 285H's archive drive through junctions "
                 "(results/decisions.md, 2026-11-09 (afternoon), item 1(c)), and their split into --only-file "
                 "parts. Written by analysis/disk_links.py plan from committed files only; design data, no outcome."),
        "version": VERSION,
        "run_id": a.run,
        "config": {"path": cfg_rel, "sha256": _sha256(cfg_path)},
        "only_file": None if only_path is None else {"path": _input_rel(only_path), "sha256": _sha256(only_path)},
        "started_files": [{"path": _input_rel(p), "sha256": _sha256(p)} for p in started],
        "n_loops": len(loops),
        "max_part_gb": a.max_part_gb,
        "projection": ("harness/runner.py projected_bytes of a loop not yet started (Session._remaining with no "
                       "records: max_attempts + 1 attempts and K valid proposals left), on runner.CardData's stream "
                       "layout and each instance card's n_classes"),
        "target": "live/<run_id>/loops/<loop_id> below the drive's archive folder (the folder holding VOLUME.json)",
        "projected_bytes_total": sum(sizes),
        "projected_gb_total": round(sum(sizes) / GB, 3),
        "parts": part_recs,
        "loops": [{"loop_id": s.loop_id, "part": part_of[i], "target": _rel_target(a.run, s.loop_id),
                   "projected_bytes": sizes[i]} for i, s in enumerate(loops)],
    }
    files[f"{a.run}.json"] = (json.dumps(reg, indent=1, ensure_ascii=True) + "\n").encode("utf-8")

    # never rewrite an output silently, never leave a stale part, never delete
    part_re = re.compile(re.escape(a.run) + r"-part[0-9]+\.txt", re.IGNORECASE)
    if out_dir.exists():
        if not da._real_dir(out_dir):
            raise Fail("outputs", "the registry folder is not a real folder")
        for e in da._entries(out_dir):
            if part_re.fullmatch(e.name) and e.name not in files:
                raise Fail("outputs", f"a part file this plan does not write: {e.name}")
    for name, body in files.items():
        p = out_dir / name
        if os.path.lexists(p) and (da._real_file(p) is None or p.read_bytes() != body):
            raise Fail("outputs", f"{name} exists and differs")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        p = out_dir / name
        if os.path.lexists(p):
            continue  # identical already
        tmp = out_dir / (name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    return OK_PLAN


# the registry ------------------------------------------------------------------------------------------------------
def _input_ok(rec) -> bool:
    if not (isinstance(rec, dict) and isinstance(rec.get("path"), str) and isinstance(rec.get("sha256"), str)):
        return False
    p = Path(rec["path"])
    p = p if p.is_absolute() else REPO_ROOT / p
    return da._real_file(p) is not None and _sha256(p) == rec["sha256"]


def load_registry(run: str) -> dict:
    """The run's committed registry, checked: its structure, its inputs' and part files' sha256, each part file's
    loop list against its loops, and the registry and its part files committed and unchanged from HEAD (``_committed``,
    plan's hook for its inputs). Raises ``Fail("registry")``."""
    path = Path(REGISTRY_DIR) / f"{run}.json"
    if da._real_file(path) is None:
        raise Fail("registry", f"no registry for the run {run}")
    try:
        reg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Fail("registry", "not JSON") from None
    try:
        ok = (isinstance(reg, dict) and reg.get("version") == VERSION and reg.get("run_id") == run
              and _input_ok(reg.get("config"))
              and (reg.get("only_file") is None or _input_ok(reg.get("only_file")))
              and isinstance(reg.get("started_files"), list) and all(_input_ok(r) for r in reg["started_files"])
              and isinstance(reg.get("loops"), list) and isinstance(reg.get("parts"), list)
              and reg["loops"] and reg["parts"] and reg.get("n_loops") == len(reg["loops"]))
        if not ok:
            raise Fail("registry", "structure or inputs")
        seen = set()
        for e in reg["loops"]:
            lid = e.get("loop_id") if isinstance(e, dict) else None
            if not (isinstance(lid, str) and LOOP_ID_RE.fullmatch(lid) and lid.casefold() not in seen
                    and e.get("target") == _rel_target(run, lid) and _int(e.get("part"))
                    and 1 <= e["part"] <= len(reg["parts"]) and _int(e.get("projected_bytes"))
                    and e["projected_bytes"] >= 0):
                raise Fail("registry", "a loop entry")
            seen.add(lid.casefold())
        for k, prt in enumerate(reg["parts"], start=1):
            ids = [e["loop_id"] for e in reg["loops"] if e["part"] == k]
            if not (isinstance(prt, dict) and prt.get("part") == k and prt.get("file") == f"{run}-part{k}.txt"
                    and prt.get("n_loops") == len(ids) and ids
                    and prt.get("projected_bytes") == sum(e["projected_bytes"] for e in reg["loops"]
                                                          if e["part"] == k)):
                raise Fail("registry", f"part {k}")
            pf = Path(REGISTRY_DIR) / prt["file"]
            if da._real_file(pf) is None or _sha256(pf) != prt.get("sha256") or _selection(pf) != ids:
                raise Fail("registry", f"part {k}'s file")
        if [e["part"] for e in reg["loops"]] != sorted(e["part"] for e in reg["loops"]):
            raise Fail("registry", "parts out of order")
        if not _committed([path] + [Path(REGISTRY_DIR) / prt["file"] for prt in reg["parts"]]):
            raise Fail("registry", f"run {run}: the registry or a part file is not committed, or differs from HEAD")
    except Fail:
        raise
    except Exception:
        raise Fail("registry", traceback.format_exc()) from None
    return reg


def registry_runs() -> list[str]:
    """The registry folder's runs, which must be exactly ``EXPECTED_RUNS``, each registry JSON and each of its part
    files (``<run>-part<k>.txt``) committed and unchanged from HEAD. Raises ``Fail("registry")``."""
    d = Path(REGISTRY_DIR)
    if not da._real_dir(d):
        raise Fail("registry", "no registry folder")
    entries = da._entries(d)
    regs = [e for e in entries if e.name.casefold().endswith(".json")]
    if any(da._entry_reparse(e) or not e.is_file(follow_symlinks=False) for e in regs):
        raise Fail("registry", "a registry is not a regular file")
    runs = sorted(e.name[:-5] for e in regs)
    if runs != sorted(EXPECTED_RUNS):
        raise Fail("registry", "a registry is missing, or one is not expected")
    part_re = re.compile("(" + "|".join(re.escape(r) for r in runs) + r")-part[0-9]+\.txt")
    files = [d / e.name for e in regs] + [d / e.name for e in entries if part_re.fullmatch(e.name)]
    try:
        ok = _committed(files)
    except Exception:
        raise Fail("registry", traceback.format_exc()) from None
    if not ok:
        raise Fail("registry", "a registry or part file is not committed, or differs from HEAD")
    return list(EXPECTED_RUNS)


def _part_ok(reg: dict, part: int) -> None:
    if not 1 <= part <= len(reg["parts"]):
        raise Fail("arguments")


# the started record --------------------------------------------------------------------------------------------------
def _started_path(raw: Path, run: str) -> Path:
    return Path(raw) / da.ARCHIVE / f"disk_links-{run}-started.json"


def read_started(raw: Path, run: str, reg: dict) -> frozenset[str] | None:
    """The run's started record (the registry loops started on C: before its first link), or None if there is none.
    A record that is not a regular file, is malformed or names a loop the registry does not have is ``raw tree``."""
    arch = Path(raw) / da.ARCHIVE
    if not os.path.lexists(arch):
        return None
    if not da._real_dir(arch):
        raise Fail("raw tree", "the archive folder is not a real folder")
    p = _started_path(raw, run)
    if not os.path.lexists(p):
        return None
    if da._real_file(p) is None:
        raise Fail("raw tree", f"run {run}: the started record is not a regular file")
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Fail("raw tree", f"run {run}: the started record is not JSON") from None
    ids = {e["loop_id"] for e in reg["loops"]}
    got = rec.get("started") if isinstance(rec, dict) else None
    if not (isinstance(rec, dict) and set(rec) == set(STARTED_KEYS) and _int(rec["version"])
            and rec["version"] == VERSION and rec["run_id"] == run and isinstance(rec["written_utc"], str)
            and isinstance(got, list) and all(isinstance(x, str) and x in ids for x in got)
            and len(set(got)) == len(got)):
        raise Fail("raw tree", f"run {run}: the started record is malformed")
    return frozenset(got)


def _write_started(raw: Path, run: str, started: list[str]) -> None:
    """The run's first link: create the started record exclusively and fsync it; it is never rewritten."""
    arch = Path(raw) / da.ARCHIVE
    if not os.path.lexists(arch):
        with contextlib.suppress(FileExistsError):
            os.mkdir(arch)
    if not da._real_dir(arch):
        raise Fail("raw tree", "the archive folder is not a real folder")
    body = (json.dumps({"version": VERSION, "run_id": run, "started": started, "written_utc": records.utc_now()},
                       indent=1) + "\n").encode("utf-8")
    try:
        _create_exclusive(_started_path(raw, run), body)
    except FileExistsError:
        raise Fail("live runner", f"run {run}: the started record appeared during this link") from None


# the checks shared by link and guard -----------------------------------------------------------------------------
def _volume_uuid(dest: Path) -> str:
    if not da._marker_ok(dest):
        raise Fail("marker")
    return json.loads((Path(dest) / da.MARKER).read_text(encoding="utf-8"))["volume_uuid"]


def _drive(dest: Path, raw: Path) -> tuple[str, str, int]:
    """(volume_uuid, the junctions' target base, dest's st_dev), after the marker and volume checks."""
    vu = _volume_uuid(dest)
    rule = check_volumes(dest, raw)
    if rule is not None:
        raise Fail(rule)
    try:
        base = junction_base(dest)
        dev = _st_dev(dest)
    except (OSError, ValueError):
        raise Fail("volume", traceback.format_exc()) from None
    return vu, base, dev


def _raw_run(raw: Path, run: str) -> Path:
    """``<raw>/loops/<run>/loops``, after the raw-tree checks (nothing followed)."""
    loops = Path(raw) / "loops"
    if not da._real_dir(loops):
        raise Fail("raw tree", "the loops folder is missing or a reparse point")
    rd = loops / run
    inner = rd / "loops"
    if not _real_dir_or_absent(rd) or (os.path.lexists(rd) and not _real_dir_or_absent(inner)):
        raise Fail("raw tree", f"run {run}: its folder or loops folder is not a real folder")
    return inner


def _live_ok(p: Path, run: str, loop: str, vu: str) -> bool:
    if da._real_file(p) is None:
        return False
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(rec, dict) and set(rec) == set(LIVE_KEYS) and rec["run_id"] == run and \
        rec["loop_id"] == loop and rec["volume_uuid"] == vu


def _dest_loops(dest: Path, run: str) -> Path:
    """``<dest>\\live\\<run>\\loops``; each level present must be a real folder (``dest tree``)."""
    cur = Path(dest)
    for part in (LIVE, run, "loops"):
        cur = cur / part
        if not _real_dir_or_absent(cur):
            raise Fail("dest tree", f"run {run}: a drive folder is not a real folder")
    return cur


def check_loop(inner: Path, dest_loops: Path, base: str, run: str, loop: str, vu: str, dev: int,
               started: frozenset[str] | None) -> str:
    """One registry loop: "junction" (correct), "real" (started on C: before linking) or "absent"; any other state
    raises its ``Fail``. ``started`` is the started record, or None before the run's first link (any real folder
    may then be a loop started before linking). Nothing is followed except the junction itself, after its target is
    checked."""
    c = inner / loop
    try:
        st = os.lstat(c)
    except FileNotFoundError:
        return "absent"
    if da._reparse_st(st) or os.path.isjunction(c):
        if not os.path.isjunction(c):
            raise Fail("wrong target", f"{loop}: a reparse point that is not a junction")
        try:
            got = os.readlink(c)
        except OSError:
            raise Fail("wrong target", f"{loop}: unreadable") from None
        if _norm(got) != _norm(_target(base, run, loop)):
            raise Fail("wrong target", loop)
        try:
            d = _st_dev(c)
        except OSError:
            raise Fail("dangling", loop) from None
        if not _live_ok(c / LIVE_MARKER, run, loop, vu):
            raise Fail("live marker", loop)
        if d != dev:
            raise Fail("wrong device", loop)
        return "junction"
    if stat.S_ISDIR(st.st_mode):
        if os.path.lexists(dest_loops / loop):
            raise Fail("replaced", f"{loop}: a real folder on C:, and its drive folder exists")
        if started is not None and loop not in started:
            raise Fail("unlinked start", f"{loop}: a real folder on C: the started record does not list")
        if da._real_file(c / SPEC) is None:
            raise Fail("replaced", f"{loop}: a real folder on C: without spec.json")
        return "real"
    raise Fail("raw tree", f"{loop}: not a folder")


class RunState(NamedTuple):
    states: dict[str, str]  # loop id: "junction", "real" or "absent", in the registry's order
    to_link: list[str]  # the loops of the part being linked that have no path on C: (link only)
    record: frozenset[str] | None  # the started record as read (None: none)
    linked: bool  # a reparse point sits among the direct children of <raw>/loops/<run>/loops


def check_run(raw: Path, dest: Path, run: str, reg: dict, vu: str, base: str, dev: int, part: int | None = None,
              linking: bool = False) -> RunState:
    """The presence check of one run (no space check). ``part``: that part's loops are checked strictly (no path is
    ``missing``, or, with ``linking``, a loop to link); every other loop may have no path only while its part is not
    yet linked (no loop of the part has a junction on C: or a folder on the drive)."""
    inner = _raw_run(raw, run)
    dl = _dest_loops(dest, run)
    names = {e["loop_id"].casefold() for e in reg["loops"]}
    if os.path.lexists(dl):
        for e in da._entries(dl):
            if e.name.casefold() not in names or not e.is_dir(follow_symlinks=False) or da._entry_reparse(e):
                raise Fail("dest tree", f"run {run}: an unregistered entry on the drive")
    linked = False
    if os.path.lexists(inner):
        for e in da._entries(inner):
            if da._entry_reparse(e):
                if e.name.casefold() not in names:
                    raise Fail("unregistered junction", f"run {run}: {e.name}")
                linked = True
    record = read_started(raw, run, reg)
    started = record if record is not None else (frozenset() if linked else None)
    states = {e["loop_id"]: check_loop(inner, dl, base, run, e["loop_id"], vu, dev, started) for e in reg["loops"]}
    linked_parts = {e["part"] for e in reg["loops"]
                    if states[e["loop_id"]] == "junction" or os.path.lexists(dl / e["loop_id"])}
    to_link = []
    for e in reg["loops"]:
        if states[e["loop_id"]] != "absent":
            continue
        if linking and e["part"] == part:
            to_link.append(e["loop_id"])
        elif e["part"] == part or e["part"] in linked_parts:
            raise Fail("missing", e["loop_id"])
    return RunState(states, to_link, record, linked)


def _unregistered_runs_unlinked(raw: Path, runs: list[str]) -> None:
    """No reparse point among the direct children of ``<raw>/loops/<run>/loops`` of a run with no registry (the paid
    runs stay on C:, approved item 1(b)); judged by lstat, never followed."""
    loops = Path(raw) / "loops"
    if not da._real_dir(loops):
        raise Fail("raw tree", "the loops folder is missing or a reparse point")
    known = {r.casefold() for r in runs}
    for e in da._entries(loops):
        if e.name.casefold() in known:
            continue
        if da._entry_reparse(e):
            raise Fail("raw tree", f"{e.name} (no registry): the run folder is a reparse point")
        if not e.is_dir(follow_symlinks=False):
            continue
        inner = Path(e.path) / "loops"
        if not os.path.lexists(inner):
            continue
        if not da._real_dir(inner):
            raise Fail("raw tree", f"{e.name} (no registry): its loops folder is not a real folder")
        for le in da._entries(inner):
            if da._entry_reparse(le):
                raise Fail("unregistered junction", f"{e.name} (no registry): {le.name}")


def _runners_bytes(raw: Path) -> int:
    """The ``projected_remaining_gb`` of every live runner of a registry run, in bytes: each
    ``<raw>/loops/<run>/status.json`` read as ``runner.Session._disk_check`` reads it, except that one that cannot be
    read (its runner may be live), or a live runner's figure that cannot be read, is ``dest space`` (fail closed)."""
    total = 0
    for run in registry_runs():
        rd = Path(raw) / "loops" / run
        if not os.path.lexists(rd):
            continue
        if not da._real_dir(rd):
            raise Fail("raw tree", f"run {run}: its folder is not a real folder")
        p = rd / "status.json"
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            continue
        if da._reparse_st(st) or not stat.S_ISREG(st.st_mode):
            raise Fail("dest space", f"run {run}: status.json is not a regular file")
        try:
            rec = records.read_json(p)
            alive = records.process_alive(rec["pid"], rec.get("created"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise Fail("dest space", f"run {run}: status.json cannot be read, so its runner may be live") from None
        if not alive:
            continue
        try:
            gb = float(rec["runner"].get("projected_remaining_gb") or 0.0)
        except (KeyError, TypeError, ValueError, AttributeError):
            raise Fail("dest space", f"run {run}: a live runner's projected_remaining_gb cannot be read") from None
        if not math.isfinite(gb) or gb < 0:
            raise Fail("dest space", f"run {run}: a live runner's projected_remaining_gb is not a size")
        total += math.ceil(gb * GB)
    return total


# link -------------------------------------------------------------------------------------------------------------
def _dest_state(dest_loops: Path, run: str, loop: str, vu: str) -> str:
    """A loop's drive folder before linking: "absent", "empty" or "marked" (holds exactly a correct LIVE.json)."""
    t = dest_loops / loop
    if not os.path.lexists(t):
        return "absent"
    if not da._real_dir(t):
        raise Fail("dest tree", f"{loop}: the drive folder is not a real folder")
    names = [e.name for e in da._entries(t)]
    if not names:
        return "empty"
    if names == [LIVE_MARKER]:
        if not _live_ok(t / LIVE_MARKER, run, loop, vu):
            raise Fail("live marker", f"{loop}: a resumed drive folder's LIVE.json")
        return "marked"
    raise Fail("dest tree", f"{loop}: the drive folder holds other files")


def _write_live(p: Path, run: str, loop: str, vu: str) -> None:
    body = (json.dumps({"run_id": run, "loop_id": loop, "volume_uuid": vu}, indent=1) + "\n").encode("utf-8")
    _create_exclusive(p, body)


def _live(raw: Path) -> None:
    why = da.live_reason(raw)
    if why is not None:
        raise Fail("live runner", why)


def _link(a, raw: Path, dest: Path) -> str:
    if not RUN_ID_RE.match(a.run):
        raise Fail("arguments")
    if not raw.is_dir():
        raise Fail("raw tree", "no raw root")
    vu, base, dev = _drive(dest, raw)
    reg = load_registry(a.run)
    _part_ok(reg, a.part)
    _raw_run(raw, a.run)
    _live(raw)
    rs = check_run(raw, dest, a.run, reg, vu, base, dev, part=a.part, linking=True)  # all before anything is made
    inner = _raw_run(raw, a.run)
    dl = _dest_loops(dest, a.run)
    todo = []
    for loop in rs.to_link:
        for s in (str(inner / loop), _target(base, a.run, loop)):
            if UNSAFE_RE.search(s):
                raise Fail("unsafe path")
        todo.append((loop, _dest_state(dl, a.run, loop, vu)))
    first = rs.record is None and not rs.linked
    if first or todo:
        _live(raw)  # again, just before anything is made
    if first:
        _write_started(raw, a.run, [lid for lid, s in rs.states.items() if s == "real"])
    if todo:
        for p in (inner.parent, inner):
            if not os.path.lexists(p):
                with contextlib.suppress(FileExistsError):
                    os.mkdir(p)
            if not da._real_dir(p):
                raise Fail("raw tree", "the run's folder is not a real folder")
        cur = Path(dest)
        for part in (LIVE, a.run, "loops"):
            cur = cur / part
            if not os.path.lexists(cur):
                with contextlib.suppress(FileExistsError):
                    os.mkdir(cur)
            if not da._real_dir(cur):
                raise Fail("dest tree", "a drive folder is not a real folder")
        for loop, state in todo:
            t = dl / loop
            if state == "absent":
                os.mkdir(t)
            if state in ("absent", "empty"):
                _write_live(t / LIVE_MARKER, a.run, loop, vu)
            make_junction(inner / loop, _target(base, a.run, loop))
            try:
                ok = check_loop(inner, dl, base, a.run, loop, vu, dev, None) == "junction"
            except Fail as f:
                raise Fail("link", f"{loop}: after mklink: {f.rule}") from None
            if not ok:
                raise Fail("link", f"{loop}: no junction after mklink")
    check_run(raw, dest, a.run, reg, vu, base, dev, part=a.part)
    return OK_LINK


# guard ------------------------------------------------------------------------------------------------------------
def _guard(a, raw: Path, dest: Path) -> str:
    if a.all:
        if a.part is not None:
            raise Fail("arguments")
        vu, base, dev = _drive(dest, raw)
        runs = registry_runs()
        regs = {run: load_registry(run) for run in runs}
        for run, reg in regs.items():
            check_run(raw, dest, run, reg, vu, base, dev)
        _unregistered_runs_unlinked(raw, runs)
        return OK_GUARD_ALL
    if not RUN_ID_RE.match(a.run):
        raise Fail("arguments")
    vu, base, dev = _drive(dest, raw)
    reg = load_registry(a.run)
    if a.part is not None:
        _part_ok(reg, a.part)
    check_run(raw, dest, a.run, reg, vu, base, dev, part=a.part)
    if a.part is not None:
        need = reg["parts"][a.part - 1]["projected_bytes"] + _runners_bytes(raw) + int(FLOOR_GB * GB)
        if _free_bytes(dest) < need:
            raise Fail("dest space")
    return OK_GUARD


# the CLI ----------------------------------------------------------------------------------------------------------
class _Parser(argparse.ArgumentParser):
    """Argument errors become ``FAIL: arguments``: argparse never prints usage or help."""

    def error(self, message):
        raise Fail("arguments")

    def exit(self, status=0, message=None):
        raise Fail("arguments")


def _positive(text: str) -> float:
    v = float(text)
    if not math.isfinite(v) or v <= 0:
        raise ValueError("must be a positive number")
    return v


def _part(text: str) -> int:
    if not re.fullmatch(r"[0-9]{1,4}", text) or int(text) < 1:
        raise ValueError("a part number")
    return int(text)


def _parser() -> _Parser:
    ap = _Parser(prog="analysis.disk_links", add_help=False, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    p = sub.add_parser("plan", add_help=False, allow_abbrev=False)
    p.add_argument("--run", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--only-file", default=None)
    p.add_argument("--started-file", action="append", default=None)
    p.add_argument("--max-part-gb", type=_positive, default=DEFAULT_MAX_PART_GB)
    p = sub.add_parser("link", add_help=False, allow_abbrev=False)
    p.add_argument("--dest", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--part", type=_part, required=True)
    p.add_argument("--raw", default=None)
    p = sub.add_parser("guard", add_help=False, allow_abbrev=False)
    p.add_argument("--dest", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--all", action="store_true")
    p.add_argument("--part", type=_part, default=None)
    p.add_argument("--raw", default=None)
    return ap


def _log(raw: Path | None, text: str) -> None:
    """Append to <raw>/archive/disk_links.log when the raw root exists (link, guard), else to the temp folder's
    bll-disk-links.log (plan, or no raw root). Never printed; a log that cannot be written is let go."""
    try:
        if raw is not None and Path(raw).is_dir():
            arch = Path(raw) / da.ARCHIVE
            arch.mkdir(exist_ok=True)
            path = arch / LOG
        else:
            path = Path(FALLBACK_LOG_DIR if FALLBACK_LOG_DIR is not None else tempfile.gettempdir()) / TEMP_LOG
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"--- {records.utc_now()} pid {os.getpid()}\n{text.rstrip()}\n")
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    out = sys.stdout
    buf = io.StringIO()
    raw: Path | None = None
    detail = None
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            a = _parser().parse_args(argv)
            if a.cmd == "plan":
                if a.config == "" or a.only_file == "" or "" in (a.started_file or []):
                    raise Fail("arguments")
                line1 = _plan(a)
            else:
                if a.raw == "" or a.dest == "":
                    raise Fail("arguments")
                raw = Path(a.raw).absolute() if a.raw is not None else Path(DEFAULT_RAW)
                dest = Path(a.dest).absolute()
                line1 = (_link if a.cmd == "link" else _guard)(a, raw, dest)
        except Fail as e:
            line1, detail = f"FAIL: {e.rule}", e.detail
        except BaseException as e:
            line1, detail = f"FAIL: error {type(e).__name__}", traceback.format_exc()
    if detail is not None or buf.getvalue():  # every Fail's detail (and any stray output) goes to the log only
        _log(raw, "\n".join(x for x in (line1, detail, buf.getvalue()) if x))
    print(line1, file=out)  # exactly one line: no path, count, loop id, size or free-space figure
    out.flush()
    return 0 if line1.startswith("ok: ") else 1


if __name__ == "__main__":
    sys.exit(main())
