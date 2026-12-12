r"""Move finished loops' prediction files to the 285H's archive drive (results/decisions.md, 2026-11-09 (afternoon),
approved items 1(a) and 2).

    uv run python -m analysis.disk_archive init --dest <dir>
    uv run python -m analysis.disk_archive preds --dest <dir> [--raw results/raw] [--max-minutes M] [--limit-gb G]
    uv run python -m analysis.disk_archive verify --dest <dir>

``init`` writes ``<dir>\VOLUME.json`` (``volume_uuid``, ``created_utc``, ``purpose`` "bottomless archive") once and
never overwrites it: an existing marker is refused. ``preds`` moves the prediction files. ``verify`` re-reads every
file the drive's manifest lists from the device and compares its size and sha256 (it writes nothing). ``--raw`` is
the raw records' root (default ``<repo>/results/raw``; an empty value is refused as ``FAIL: arguments``); ``init``
and ``verify`` use the default.

**What moves.** Exactly ``<raw>/loops/<run>/loops/<loop>/attempts/a<4 digits>/pred.npy`` (``harness/loop.py``,
``Loop._persist``), mirrored to ``<dest>/preds/<the same relative path>``, when all of these hold:

- ``<run>`` is not ``draws`` (the starter caches under ``results/raw/loops/draws/`` are never touched);
- none of ``<raw>/loops``, ``<run>``, its ``loops`` folder, ``<loop>``, ``attempts``, ``a####`` or the file itself is
  a reparse point (a junction or a symlink). Such an entry is skipped and never followed: each level is listed with
  ``os.scandir`` and judged without following links (``is_symlink``, ``is_junction``,
  ``FILE_ATTRIBUTE_REPARSE_POINT``); nothing here uses ``os.walk`` or ``rglob``, which descend into junctions;
- the loop is done by the runner's own definition (``harness/runner.py``, ``Session._loop_info`` and ``_done``): its
  ``loop.json``, read with ``records.read_json``, is a JSON object whose ``done`` is true. A missing or unreadable
  loop.json is not done. The mover reads nothing else of a loop's records;
- the loop is not in the spot-check keep set (below).

Nothing else under the raw root is copied, moved or deleted. The only deletions are a verified source ``pred.npy``,
a ``.part`` file the mover created, and a destination copy it has just written that failed verification. There is no
``rmtree``; emptied attempt folders stay.

**The spot-check keep set.** ``analysis/spotcheck.py`` is the only reader of these files (``Session._held_diffs``,
:894-907): for each instance it reads the ``pred_path`` of the final incumbent of one loop. The loops come from
spotcheck's own selection, imported and not copied: ``SpotSettings()`` and ``load_loops`` (from the committed config
``harness/configs/m2-f1-grid.json``), crossed with ``SpotSettings.run_ids``. These are the 12 loops
``main-<instance>-d0-n2000-F1-D1-K100-luna-flex`` of run ``m2-f1-grid``: F1, n = 2,000, draw 0 of the luna grid.
**Every** ``pred.npy`` of those 12 loops stays on C:, not only the final incumbent's. Finding that one file needs
spotcheck's ``final_incumbent``, which reads the loop's records (accepted flags, outcome fields). Spotcheck reads a
file only for a loop that passes ``inspect_loop``, whose checks also read the master key (``fit_seed``,
``_check_pinned``). The mover reads neither. The cost is that the other prediction files of those 12 loops stay on
C:, at most one per valid proposal kept for full scoring (K = 100 each), 16.7 MB apiece. If the selection cannot be
loaded, or is empty, the mover refuses (``FAIL: keep set``).

**Before anything moves** (each refusal is ``FAIL: <rule>``):

1. ``busy``: another mover holds ``<raw>/archive/mover.lock`` (``records.take_lock``; a dead holder's lock is taken
   over).
2. ``marker``: ``<dest>\VOLUME.json`` is missing or malformed.
3. ``not NTFS``, ``same volume`` or ``volume``: the destination's volume is checked by ``check_volumes``. It must be
   NTFS (``GetVolumeInformationW``). It must not be the raw root's volume, compared by volume GUID
   (``GetVolumePathNameW`` and ``GetVolumeNameForVolumeMountPointW`` on each real path) and by ``st_dev``. If the
   check cannot be made, the result is ``volume``. The CLI has no override; tests replace the module-level
   ``check_volumes``.
4. ``live runner``: a runner, loop or detached job on this machine is live, **or its state cannot be read** (fail
   closed). The repo's own liveness checks are reused:
   - ``paid.lock``, each run's ``run.lock`` and each real loop folder's ``lock.json``, read as ``records.take_lock``
     reads them (``records.lock_holder``, ``records.holder_alive``; an unreadable lock is held);
   - each run's ``status.json``, read as ``runner.Session._disk_check`` reads it (``records.process_alive`` on its pid
     and creation time; an unreadable one counts as live here);
   - every ``<raw>/runs/<job>/launch.json`` (``bottomless.detach``), through ``harness.slots._launch_alive``. This is
     the detach record's alive rule (pid plus creation time) in ctypes, without the PowerShell subprocess that
     ``detach.alive`` starts. An unreadable record counts as live. A record naming one of this process's ancestors
     (Toolhelp32 parent chain, each parent created before its child) is the mover's own launcher, and is not a
     runner;
   - the machine-wide CPU slot files (``harness.slots``, ``LOCAL\slots\slot-*.json``) held by a live process.
   When the mover runs with the account's full token, a lock, status or launch record (slot files included) whose
   pid this account cannot open (``_foreign``: ``OpenProcess`` with ``PROCESS_QUERY_LIMITED_INFORMATION`` fails with
   exactly ``ERROR_ACCESS_DENIED``) names another account's process, such as a system service that Windows gave an
   old record's pid, and does not count as live (approved 2026-11-10): everything this project starts runs under the
   researcher's own account, which, within this logon session, can open its own processes with that right, even
   elevated ones. The rule applies only with a full token: ``_foreign`` first reads this thread's effective token
   (its impersonation token, else the process token), and if that token is restricted or an AppContainer token, or
   cannot be read, the rule is off. Under such a sandboxed token the account's own processes refuse too, so a record
   naming one counts as live, as before. Every other state that cannot be read still counts as live.
   A run folder under ``<raw>/loops`` that is a reparse point, or ``<raw>/loops`` itself being one, cannot be read
   without following it, so it also counts as ``live runner``. A loop folder that is a junction (the controls' planned
   junctions) is skipped; its run's ``run.lock`` and ``status.json`` cover it. These checks run again after the keep
   set and the eligibility scan, just before the first file (the scan can take a minute or more), and then every
   60 s between files. Under the Claude desktop app, a session's %LOCALAPPDATA% may be redirected, so the slot check may
   see an empty folder there; the other checks do not depend on it.
5. ``keep set``: see above.
6. ``dest space``: the destination's free space must be at least min(sum of the eligible files' sizes, the
   ``--limit-gb`` limit) + 5 GB. Neither the sum nor the free space is ever printed or logged.

**Per file**, in this order, resumable at every step:

- (a) If the drive's manifest has a verified entry for this relative path, and the destination file exists with that
  size, re-verify as in (c). The source is hashed too, so the source, the device read and the entry must all agree.
  If they match, delete the source. A mismatch keeps both files and stops with ``FAIL: verify``. Unlike (c), (a)
  deletes neither file, because that destination copy matched its verified manifest entry on an earlier run, so a
  mismatch here most likely means the source changed since (for example a rerun under the same loop id), and a
  person decides which file is right.
- (b) Otherwise, copy the source to ``<dest>/preds/<rel>.part`` while streaming its sha256. A stale ``.part`` name
  is first removed with ``os.remove`` (which unlinks only that name, so a hard link's other names keep their bytes)
  and then created afresh in exclusive mode (``"xb"``). Then flush, ``os.fsync``, ``os.replace`` to the final name
  and fsync again.
- (c) Verify by reading the destination back from the device, not from the file cache: ``CreateFileW`` with
  ``FILE_FLAG_NO_BUFFERING`` into a ``VirtualAlloc`` (page-aligned) buffer, in chunks that are multiples of the volume's
  sector size (``GetDiskFreeSpaceW``). Compare its size and sha256 with the source's. On a mismatch, delete only the
  bad destination copy, keep the source, and stop with ``FAIL: verify``. On both (a) and (c), the log (never the
  output) names the relative path and which comparison failed.
- (d) Append ``{"rel", "size", "sha256", "verified_utc"}`` to ``<dest>/preds/manifest.jsonl``, then to
  ``<raw>/archive/preds-manifest.jsonl``, each through ``records.append_jsonl`` (fsynced; a torn tail is cut first by
  ``records.open_jsonl``). A manifest that already holds the same entry is not appended to, so a resumed run
  writes no duplicate.
- (e) Only then delete the source, and only if it is still the file that was copied (same index, size and mtime).

``--limit-gb G`` stops cleanly, before the next file, once about G GB have moved. ``--max-minutes M`` stops cleanly
after the current file once M minutes have passed. Both resume when run again. While it runs, the mover rewrites
``<raw>/archive/status.json`` (``state``, ``updated_utc``, ``pid``, ``created``; ``state`` is "running", then
"finished" or "failed"; ``pid`` and ``created`` come from ``records.self_identity``, as in the runner's status.json,
so a watcher can rule out a reused pid with ``records.process_alive``). Tracebacks, any stray output, which liveness
check refused (a fixed phrase, no path) and a verify mismatch's detail go to ``<raw>/archive/disk_archive.log``.

**Output contract** (the 285H's item-10 exception, approved item 2; outcome blinding). Every command prints exactly
one line, line 1, and nothing on stderr. Line 1 is exactly one of ``OK_LINES``, or ``FAIL: <rule>`` with a rule from
``FAIL_RULES``, or ``FAIL: error <ExceptionClassName>`` for an unexpected exception (traceback to the log). No path,
count, loop id or size reaches stdout or stderr: the work runs with both redirected into a buffer, which goes to the
log. No free-space figure is printed or logged, for either volume: two runs' figures would difference to the bytes
moved between them, and so to a count of prediction files (blinding). The ``dest space`` check reads the free space
only to compare it. The exit code is 0 for ok and 1 for FAIL. Argument errors print ``FAIL: arguments`` and nothing
else; there is no ``--help``, so this docstring is the help.

**What this does not protect.** The drive holds the only copy of every moved file (approved: no backup). The mover
sees only this machine's processes and records. It cannot see Docker containers, a runner started under other raw
roots, or a session whose slot files the desktop app redirects. A runner started under another account would not count
as live (``_foreign``), nor would a runner started elevated in another logon session (for example an administrator's
SSH session or a scheduled task); nothing in this project starts runners that way. Run from a sandboxed (restricted
or AppContainer) token, the mover refuses as before: such a token cannot open the account's own processes either, so
``_foreign`` is off there and a record it cannot check counts as live (the old fail-closed behaviour). A run started
after the last 60 s re-check can overlap the current file.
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
import shutil
import stat
import sys
import time
import traceback
import uuid
from pathlib import Path

from bottomless.seeds import REPO_ROOT
from harness import records

DEFAULT_RAW = REPO_ROOT / "results" / "raw"
SLOTS_ROOT: Path | None = None  # None: harness.slots.slots_root() (LOCAL\slots); tests point it at their own folder
PURPOSE = "bottomless archive"
MARKER = "VOLUME.json"
PREDS = "preds"
MANIFEST = "manifest.jsonl"  # on the drive, under <dest>/preds
ARCHIVE = "archive"  # <raw>/archive: the C: manifest, status, log and lock
LOCAL_MANIFEST = "preds-manifest.jsonl"
STATUS = "status.json"
LOG = "disk_archive.log"
LOCK = "mover.lock"
DRAWS = "draws"
PRED = "pred.npy"
# used with fullmatch only (a "$" anchor would also accept a trailing newline)
ATTEMPT_RE = re.compile(r"a[0-9]{4}")
REL_RE = re.compile(r"loops/([^/\\:\n]+)/loops/([^/\\:\n]+)/attempts/a[0-9]{4}/pred\.npy")
SHA_RE = re.compile(r"[0-9a-f]{64}")
GB = 1e9
MARGIN_BYTES = 5 * 10 ** 9
CHUNK = 1 << 20
STATUS_EVERY_S = 15.0
RECHECK_EVERY_S = 60.0

OK_ALL = "ok: all eligible prediction files moved"
OK_TIME = "ok: time limit reached, run again to continue"
OK_SIZE = "ok: size limit reached, run again to continue"
OK_NOTHING = "ok: nothing to move"
OK_INIT = "ok: init"
OK_VERIFIED = "ok: verified"
OK_LINES = (OK_ALL, OK_TIME, OK_SIZE, OK_NOTHING, OK_INIT, OK_VERIFIED)
FAIL_RULES = ("arguments", "raw tree", "busy", "marker", "marker exists", "not NTFS", "same volume", "volume",
              "live runner", "keep set", "manifest", "dest tree", "dest space", "source", "verify")


class Fail(Exception):
    """A refusal or a stop with a fixed rule (``FAIL_RULES``); ``detail`` goes to the log, never to the output."""

    def __init__(self, rule: str, detail: str | None = None):
        if rule not in FAIL_RULES:
            raise ValueError(f"unknown rule {rule!r}")
        super().__init__(rule)
        self.rule, self.detail = rule, detail


def _fault(point: str, path: Path) -> None:
    """Tests replace this to stop at a step ("after_part", "after_replace", "after_dest_manifest", "after_manifest");
    ``path`` is the destination file of that step (the .part file at "after_part")."""


_clock = time.monotonic  # tests replace this for --max-minutes


# Windows: volumes, the unbuffered device read, the process tree ---------------------------------------------------
_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_OPEN_EXISTING = 3
_FILE_FLAG_NO_BUFFERING = 0x20000000
_FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
_FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
DEVICE_READ_FLAGS = _FILE_FLAG_NO_BUFFERING | _FILE_FLAG_SEQUENTIAL_SCAN | _FILE_FLAG_OPEN_REPARSE_POINT
_MEM_COMMIT, _MEM_RESERVE, _MEM_RELEASE, _PAGE_READWRITE = 0x1000, 0x2000, 0x8000, 0x04
_TH32CS_SNAPPROCESS = 0x00000002
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_ERROR_ACCESS_DENIED = 5
_TOKEN_QUERY = 0x0008
_ERROR_NO_TOKEN = 1008
_TOKEN_IS_APP_CONTAINER = 29  # TOKEN_INFORMATION_CLASS TokenIsAppContainer (a DWORD)

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.GetVolumePathNameW.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
    _k32.GetVolumePathNameW.restype = wintypes.BOOL
    _k32.GetVolumeNameForVolumeMountPointW.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
    _k32.GetVolumeNameForVolumeMountPointW.restype = wintypes.BOOL
    _k32.GetVolumeInformationW.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD, wintypes.LPDWORD,
                                           wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPWSTR, wintypes.DWORD)
    _k32.GetVolumeInformationW.restype = wintypes.BOOL
    _k32.GetDiskFreeSpaceW.argtypes = (wintypes.LPCWSTR,) + (wintypes.LPDWORD,) * 4
    _k32.GetDiskFreeSpaceW.restype = wintypes.BOOL
    _k32.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                 wintypes.DWORD, wintypes.HANDLE)
    _k32.CreateFileW.restype = wintypes.HANDLE
    _k32.ReadFile.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD, wintypes.LPVOID)
    _k32.ReadFile.restype = wintypes.BOOL
    _k32.GetFileSizeEx.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.LARGE_INTEGER))
    _k32.GetFileSizeEx.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.CloseHandle.restype = wintypes.BOOL
    _k32.VirtualAlloc.argtypes = (wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD)
    _k32.VirtualAlloc.restype = wintypes.LPVOID
    _k32.VirtualFree.argtypes = (wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD)
    _k32.VirtualFree.restype = wintypes.BOOL
    _k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.GetCurrentThread.argtypes = ()
    _k32.GetCurrentThread.restype = wintypes.HANDLE
    _k32.GetCurrentProcess.argtypes = ()
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _adv = ctypes.WinDLL("advapi32", use_last_error=True)
    _adv.OpenThreadToken.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, ctypes.POINTER(wintypes.HANDLE))
    _adv.OpenThreadToken.restype = wintypes.BOOL
    _adv.OpenProcessToken.argtypes = (wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE))
    _adv.OpenProcessToken.restype = wintypes.BOOL
    _adv.GetTokenInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
                                         wintypes.PDWORD)
    _adv.GetTokenInformation.restype = wintypes.BOOL
    _adv.IsTokenRestricted.argtypes = (wintypes.HANDLE,)
    _adv.IsTokenRestricted.restype = wintypes.BOOL
    _INVALID_HANDLE = wintypes.HANDLE(-1).value

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260)]

    _k32.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    _k32.Process32FirstW.restype = wintypes.BOOL
    _k32.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W))
    _k32.Process32NextW.restype = wintypes.BOOL

    def _win_error() -> OSError:
        return ctypes.WinError(ctypes.get_last_error())


def _existing(p: Path | None) -> Path | None:
    """``p`` or its nearest existing ancestor (None if not even the drive exists)."""
    if p is None:
        return None
    p = Path(p).absolute()
    while not p.exists():
        if p.parent == p:
            return None
        p = p.parent
    return p


def _real_path(p: Path) -> str:
    e = _existing(p)
    if e is None:
        raise FileNotFoundError("no existing folder on this path")
    real = os.path.realpath(e)
    if real.startswith("\\\\?\\") and not real.startswith("\\\\?\\UNC\\"):
        real = real[4:]
    return real


def _volume_root(p: Path) -> str:
    """The mount point of the volume holding ``p``'s real path (``GetVolumePathNameW``), e.g. ``C:\\``."""
    buf = ctypes.create_unicode_buffer(1024)
    if not _k32.GetVolumePathNameW(_real_path(p), buf, len(buf)):
        raise _win_error()
    return buf.value


def _volume_guid(root: str) -> str:
    buf = ctypes.create_unicode_buffer(1024)
    if not _k32.GetVolumeNameForVolumeMountPointW(root, buf, len(buf)):
        raise _win_error()
    return buf.value


def _fs_name(root: str) -> str:
    fs = ctypes.create_unicode_buffer(64)
    if not _k32.GetVolumeInformationW(root, None, 0, None, None, None, fs, len(fs)):
        raise _win_error()
    return fs.value


def _sector_size(p: Path) -> int:
    spc, bps, nfc, tnc = (wintypes.DWORD() for _ in range(4))
    if not _k32.GetDiskFreeSpaceW(_volume_root(p), ctypes.byref(spc), ctypes.byref(bps), ctypes.byref(nfc),
                                  ctypes.byref(tnc)):
        raise _win_error()
    return int(bps.value) or 4096


def check_volumes(dest: Path, raw: Path) -> str | None:
    """None if ``dest`` is on an NTFS volume other than ``raw``'s; else the rule: "same volume" (same volume GUID or
    same ``st_dev``), "not NTFS", or "volume" when either cannot be read. The module-level hook tests replace."""
    if sys.platform != "win32":
        return "volume"
    try:
        droot, rroot = _volume_root(dest), _volume_root(raw)
        dguid, rguid = _volume_guid(droot), _volume_guid(rroot)
        fs = _fs_name(droot)
        ddev, rdev = os.stat(_real_path(dest)).st_dev, os.stat(_real_path(raw)).st_dev
    except (OSError, ValueError):
        return "volume"
    if not dguid or not rguid:
        return "volume"
    if dguid.casefold() == rguid.casefold() or ddev == rdev:
        return "same volume"
    if fs != "NTFS":
        return "not NTFS"
    return None


def read_device(path: Path) -> tuple[int, str]:
    """(size, sha256) of ``path`` read from the device, bypassing the file cache: ``CreateFileW`` with
    ``FILE_FLAG_NO_BUFFERING`` into a page-aligned ``VirtualAlloc`` buffer, in whole multiples of the volume's sector
    size. The size is -1 when the bytes read differ from the file's size (``GetFileSizeEx``)."""
    if sys.platform != "win32":
        raise OSError("the unbuffered device read is implemented for Windows only")
    sector = _sector_size(path)
    chunk = -(-max(CHUNK, sector) // sector) * sector
    h = _k32.CreateFileW(str(Path(path)), _GENERIC_READ, _FILE_SHARE_READ, None, _OPEN_EXISTING, DEVICE_READ_FLAGS,
                         None)
    if h is None or h == _INVALID_HANDLE:
        raise _win_error()
    buf = None
    try:
        size = wintypes.LARGE_INTEGER()
        if not _k32.GetFileSizeEx(h, ctypes.byref(size)):
            raise _win_error()
        buf = _k32.VirtualAlloc(None, chunk, _MEM_COMMIT | _MEM_RESERVE, _PAGE_READWRITE)
        if not buf:
            raise _win_error()
        sha, total, got = hashlib.sha256(), 0, wintypes.DWORD()
        while True:
            if not _k32.ReadFile(h, buf, chunk, ctypes.byref(got), None):
                raise _win_error()
            n = int(got.value)
            if n:
                sha.update(ctypes.string_at(buf, n))
                total += n
            if n < chunk:  # end of file (a short read leaves the offset unaligned: never read past it)
                break
        return (total if total == size.value else -1), sha.hexdigest()
    finally:
        if buf:
            _k32.VirtualFree(buf, 0, _MEM_RELEASE)
        _k32.CloseHandle(h)


def _ancestors() -> frozenset[int]:
    """This process's live ancestors (Toolhelp32's parent ids, each parent created before its child, so a reused pid
    ends the chain). Empty when the chain cannot be read (then the mover's own launcher counts as a live job)."""
    if sys.platform != "win32":
        return frozenset()
    snap = _k32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snap is None or snap == _INVALID_HANDLE:
        return frozenset()
    parent: dict[int, int] = {}
    try:
        e = _PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = _k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            parent[int(e.th32ProcessID)] = int(e.th32ParentProcessID)
            ok = _k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        _k32.CloseHandle(snap)
    out: set[int] = set()
    pid = os.getpid()
    created = records.process_created(pid)
    while created is not None:
        ppid = parent.get(pid)
        if not ppid or ppid == pid or ppid in out:
            break
        pc = records.process_created(ppid)
        if pc is None or pc > created:
            break
        out.add(ppid)
        pid, created = ppid, pc
    return frozenset(out)


def _free_bytes(p: Path) -> int:
    """The free space of ``p``'s volume, for the ``dest space`` check only: never printed or logged (blinding)."""
    e = _existing(p)
    if e is None:
        raise FileNotFoundError("no existing folder on this path")
    return shutil.disk_usage(e).free


# file-system helpers (never following a link) ------------------------------------------------------------------
def _reparse_st(st: os.stat_result) -> bool:
    return bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT) or stat.S_ISLNK(st.st_mode)


def _entry_reparse(e: os.DirEntry) -> bool:
    return e.is_symlink() or e.is_junction() or _reparse_st(e.stat(follow_symlinks=False))


def _real_dir(p: Path) -> bool:
    """``p`` is a folder that is not a reparse point (False if it does not exist)."""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(st.st_mode) and not _reparse_st(st) and not os.path.isjunction(p)


def _real_file(p: Path) -> os.stat_result | None:
    """``p``'s lstat if it is a regular file that is not a reparse point, else None."""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return None
    return st if stat.S_ISREG(st.st_mode) and not _reparse_st(st) else None


def _entries(p: Path) -> list[os.DirEntry]:
    with os.scandir(p) as it:
        return sorted(it, key=lambda e: e.name)


def _same_file(a: os.stat_result, b: os.stat_result) -> bool:
    return (a.st_ino, a.st_dev, a.st_size, a.st_mtime_ns) == (b.st_ino, b.st_dev, b.st_size, b.st_mtime_ns)


# liveness (fail closed) -----------------------------------------------------------------------------------------
def _full_token() -> bool:
    """True only when this thread's effective token is a full token of the account: the token is read (its
    impersonation token, ``OpenThreadToken`` with ``OpenAsSelf``; else, on ``ERROR_NO_TOKEN``, the process token),
    ``TokenIsAppContainer`` is zero and ``IsTokenRestricted`` is false. A token that is restricted or an AppContainer
    (lowbox) token, or anything that cannot be read, is False. The integrity level is not checked (a lower one does
    not stop this account opening its own processes). Off Windows: always False."""
    if sys.platform != "win32":
        return False
    try:
        tok = wintypes.HANDLE()
        if not _adv.OpenThreadToken(_k32.GetCurrentThread(), _TOKEN_QUERY, True, ctypes.byref(tok)):
            if ctypes.get_last_error() != _ERROR_NO_TOKEN:
                return False
            if not _adv.OpenProcessToken(_k32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(tok)):
                return False
        if not tok.value:
            return False
        try:
            box, n = wintypes.DWORD(), wintypes.DWORD()
            if not _adv.GetTokenInformation(tok, _TOKEN_IS_APP_CONTAINER, ctypes.byref(box), ctypes.sizeof(box),
                                            ctypes.byref(n)):
                return False
            if box.value:
                return False
            ctypes.set_last_error(0)  # IsTokenRestricted returns zero both for "not restricted" and on failure
            if _adv.IsTokenRestricted(tok):
                return False
            return ctypes.get_last_error() == 0
        finally:
            _k32.CloseHandle(tok)
    except Exception:
        return False


def _foreign(pid) -> bool:
    """True only when ``pid`` names another account's process: this thread's effective token is a full token of the
    account (``_full_token``) and ``OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`` fails with exactly
    ``ERROR_ACCESS_DENIED`` (5). Under a restricted or AppContainer token, or one that cannot be read, the answer is
    False without asking. On success the handle is closed and the answer is False; any other error (87: no such
    process, among others) or failure to ask is False, and the existing liveness logic then decides. Off Windows:
    always False.

    Why such a pid cannot be one of ours (approved 2026-11-10): every job, runner, loop and lock holder this project
    starts runs under the researcher's own account, which, with its full token and within this logon session, can
    open its own processes with that right, even elevated ones. A process this account cannot open is then another
    account's (a system service, such as an svchost that Windows gave an old record's pid), so a record naming it is
    not a live runner of ours. A sandboxed token (restricted, or AppContainer) cannot open the account's own processes
    either, which is why the rule is off there (fail closed). An elevated process of this account in another logon
    session (an administrator's SSH session, a scheduled task) would also refuse, and so would count as foreign;
    nothing in this project starts runners that way."""
    if sys.platform != "win32":
        return False
    if not isinstance(pid, int) or isinstance(pid, bool) or not 0 < pid <= 0xFFFFFFFF:
        return False
    try:
        if not _full_token():
            return False
        h = _k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if h:
            _k32.CloseHandle(h)
            return False
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
    except Exception:
        return False


def _lock_live(path: Path) -> bool:
    """A lock file (``records.take_lock``'s) held by a live process, or unreadable (held, as take_lock reads it). A
    holder pid of another account's process (``_foreign``) is not held."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if _reparse_st(st) or not stat.S_ISREG(st.st_mode):
        return True
    rec = records.lock_holder(path)
    if rec is None:
        return True
    if _foreign(rec["pid"]):
        return False
    return records.holder_alive(rec)


def _status_live(path: Path) -> bool:
    """A runner's status.json whose process is alive (``runner.Session._disk_check``'s reading); unreadable: live. A
    pid of another account's process (``_foreign``) is not live."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if _reparse_st(st) or not stat.S_ISREG(st.st_mode):
        return True
    try:
        rec = records.read_json(path)
        if _foreign(rec["pid"]):
            return False
        return records.process_alive(rec["pid"], rec.get("created"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return True


def _launch_live(path: Path, ancestors: frozenset[int]) -> bool:
    """A ``bottomless.detach`` launch record whose process runs (``harness.slots._launch_alive``: pid and creation
    time); unreadable: live. A record of one of this process's ancestors is the mover's own launcher. A pid of
    another account's process (``_foreign``) is not live."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if _reparse_st(st) or not stat.S_ISREG(st.st_mode):
        return True
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    pid = rec.get("pid") if isinstance(rec, dict) else None
    if not isinstance(pid, int) or isinstance(pid, bool):
        return True
    if pid in ancestors or _foreign(pid):
        return False
    from harness.slots import _launch_alive

    return bool(_launch_alive(pid, rec.get("created")))


def _slots_root() -> Path:
    if SLOTS_ROOT is not None:
        return Path(SLOTS_ROOT)
    from harness.slots import slots_root

    return slots_root()


def live_reason(raw: Path) -> str | None:
    """What is live (or cannot be ruled out) on this machine, or None when the mover may run. Goes to no output."""
    loops = Path(raw) / "loops"
    if os.path.lexists(loops):
        if not _real_dir(loops):
            return "the loops folder is a reparse point"
        if _lock_live(loops / "paid.lock"):
            return "paid.lock"
        for e in _entries(loops):
            if e.name.casefold() == DRAWS:
                continue
            if _entry_reparse(e):
                return "a run folder is a reparse point"
            if not e.is_dir(follow_symlinks=False):
                continue
            run = Path(e.path)
            if _lock_live(run / "run.lock"):
                return "run.lock"
            if _status_live(run / "status.json"):
                return "status.json"
            inner = run / "loops"
            if not _real_dir(inner):
                continue
            for le in _entries(inner):
                if _entry_reparse(le) or not le.is_dir(follow_symlinks=False):
                    continue
                if _lock_live(Path(le.path) / "lock.json"):
                    return "a loop lock"
    runs = Path(raw) / "runs"
    if os.path.lexists(runs):
        if not _real_dir(runs):
            return "the runs folder is a reparse point"
        anc = _ancestors()
        for e in _entries(runs):
            if _entry_reparse(e):
                return "a launch folder is a reparse point"
            if e.is_dir(follow_symlinks=False) and _launch_live(Path(e.path) / "launch.json", anc):
                return "a launch record"
    slots = _slots_root()
    if os.path.lexists(slots):
        for e in _entries(slots):
            if e.name.startswith("slot-") and e.name.endswith(".json") and _lock_live(Path(e.path)):
                return "a CPU slot"
    return None


# the keep set and eligibility -----------------------------------------------------------------------------------
def keep_loops() -> frozenset[tuple[str, str]]:
    """(run id, loop id) of every loop analysis/spotcheck.py selects: its own ``SpotSettings`` and ``load_loops``."""
    from analysis import spotcheck

    settings = spotcheck.SpotSettings()
    _, specs = spotcheck.load_loops(settings)
    return frozenset((run_id, s.loop_id) for run_id in settings.run_ids for s in specs)


def loop_done(loop_dir: Path) -> bool:
    """The runner's definition (``Session._loop_info``, ``_done``): loop.json is a JSON object whose done is true."""
    p = Path(loop_dir) / "loop.json"
    if _real_file(p) is None:
        return False
    try:
        info = records.read_json(p)
    except (OSError, ValueError):
        return False
    return isinstance(info, dict) and bool(info.get("done"))


def eligible(raw: Path, keep: frozenset[tuple[str, str]]) -> list[tuple[str, Path, os.stat_result]]:
    """(relative path, source path, lstat) of every eligible ``pred.npy``, in path order (see the module docstring)."""
    out = []
    loops = Path(raw) / "loops"
    if not _real_dir(loops):
        return out
    kept = {(r.casefold(), lp.casefold()) for r, lp in keep}
    for re_ in _entries(loops):
        if re_.name.casefold() == DRAWS or _entry_reparse(re_) or not re_.is_dir(follow_symlinks=False):
            continue
        inner = Path(re_.path) / "loops"
        if not _real_dir(inner):
            continue
        for le in _entries(inner):
            if _entry_reparse(le) or not le.is_dir(follow_symlinks=False):
                continue
            if (re_.name.casefold(), le.name.casefold()) in kept or not loop_done(Path(le.path)):
                continue
            att = Path(le.path) / "attempts"
            if not _real_dir(att):
                continue
            for ae in _entries(att):
                if not ATTEMPT_RE.fullmatch(ae.name) or _entry_reparse(ae) or not ae.is_dir(follow_symlinks=False):
                    continue
                p = Path(ae.path) / PRED
                st = _real_file(p)
                if st is None or PRED not in {x.name for x in _entries(Path(ae.path))}:  # the exact name
                    continue
                out.append((f"loops/{re_.name}/loops/{le.name}/attempts/{ae.name}/{PRED}", p, st))
    return out


# manifests and the marker ---------------------------------------------------------------------------------------
def _rel_ok(rel) -> bool:
    if not isinstance(rel, str):
        return False
    m = REL_RE.fullmatch(rel)
    return bool(m) and m.group(1).casefold() != DRAWS and not ({".", ".."} & set(rel.split("/")))


def _entry_ok(e) -> bool:
    return (isinstance(e, dict) and _rel_ok(e.get("rel")) and isinstance(e.get("size"), int)
            and not isinstance(e.get("size"), bool) and e["size"] >= 0 and isinstance(e.get("sha256"), str)
            and bool(SHA_RE.fullmatch(e["sha256"])) and isinstance(e.get("verified_utc"), str))


def _manifest(path: Path, owner: bool) -> dict[str, dict]:
    """rel -> its last entry. The owner (under mover.lock) cuts a torn tail first (``records.open_jsonl``)."""
    if os.path.lexists(path) and _real_file(path) is None:
        raise Fail("manifest")
    try:
        if owner:
            records.open_jsonl(path)
        recs = records.read_jsonl(path)
    except records.RecordsDamaged:
        raise Fail("manifest") from None
    out = {}
    for e in recs:
        if not _entry_ok(e):
            raise Fail("manifest")
        out[e["rel"]] = e
    return out


def _marker_ok(dest: Path) -> bool:
    p = Path(dest) / MARKER
    if _real_file(p) is None:
        return False
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
        uuid.UUID(str(rec["volume_uuid"]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return (isinstance(rec, dict) and rec.get("purpose") == PURPOSE and isinstance(rec.get("volume_uuid"), str)
            and isinstance(rec.get("created_utc"), str))


def _dest_file(preds: Path, rel: str, create: bool) -> Path:
    """``<dest>/preds/<rel>``: every folder below ``preds`` a real folder (made when ``create``), else "dest tree"."""
    cur = Path(preds)
    for part in rel.split("/")[:-1]:
        cur = cur / part
        if create and not os.path.lexists(cur):
            try:
                os.mkdir(cur)
            except FileExistsError:
                pass
        if not _real_dir(cur):
            if not os.path.lexists(cur):
                raise FileNotFoundError("a destination folder is missing")
            raise Fail("dest tree")
    return cur / rel.split("/")[-1]


# the mover --------------------------------------------------------------------------------------------------------
def _sha_source(src: Path, st: os.stat_result) -> tuple[int, str]:
    h, n = hashlib.sha256(), 0
    with open(src, "rb") as f:
        if not _same_file(os.fstat(f.fileno()), st):
            raise Fail("source")
        while chunk := f.read(CHUNK):
            h.update(chunk)
            n += len(chunk)
    return n, h.hexdigest()


def _copy(src: Path, st: os.stat_result, part: Path) -> tuple[int, str]:
    """Copy ``src`` to ``part`` with its sha256, flushed and fsynced. A stale ``part`` name is removed first
    (``os.remove`` unlinks only that name: a hard link's other names keep their bytes) and ``part`` is then created
    in exclusive mode. A failed copy removes the .part it was writing."""
    h, n = hashlib.sha256(), 0
    with open(src, "rb") as fs:
        if not _same_file(os.fstat(fs.fileno()), st):
            raise Fail("source")
        if os.path.lexists(part):
            os.remove(part)
        made = False
        try:
            with open(part, "xb") as fd:
                made = True
                while chunk := fs.read(CHUNK):
                    h.update(chunk)
                    view = memoryview(chunk)
                    while view:
                        view = view[fd.write(view):]
                    n += len(chunk)
                fd.flush()
                os.fsync(fd.fileno())
        except BaseException:
            if made:
                with contextlib.suppress(OSError):
                    os.remove(part)
            raise
    return n, h.hexdigest()


def _replace(part: Path, dst: Path, retries: int = 5) -> None:
    for i in range(retries + 1):
        try:
            os.replace(part, dst)
            break
        except PermissionError:
            if i == retries:
                raise
            time.sleep(0.2 * 2 ** i)
    with open(dst, "r+b") as f:  # FlushFileBuffers needs a handle with write access
        os.fsync(f.fileno())


def _append(path: Path, have: dict[str, dict], entry: dict) -> None:
    old = have.get(entry["rel"])
    if old is not None and (old["size"], old["sha256"]) == (entry["size"], entry["sha256"]):
        return  # already there: a resumed run writes no duplicate
    records.append_jsonl(path, entry)
    have[entry["rel"]] = entry


def _mismatch(step: str, rel: str, src: tuple[int, str], dev: tuple[int, str] | None = None,
              entry: dict | None = None) -> str:
    """A verify mismatch's detail for the log (never the output): the step, the relative path and which comparisons
    failed (no sizes or hashes)."""
    bad = []
    if entry is not None:
        if entry["size"] != src[0]:
            bad.append("size: source vs manifest entry")
        if entry["sha256"] != src[1]:
            bad.append("manifest sha256 vs source sha256")
    if dev is None:
        bad.append("device read not made")
    else:
        if dev[0] != src[0]:
            bad.append("size: device read vs source")
        if dev[1] != src[1]:
            bad.append("device sha256 vs source sha256")
    return f"verify mismatch at step ({step}): {rel}: " + "; ".join(bad)


def _delete_source(src: Path, st: os.stat_result) -> None:
    now = _real_file(src)
    if now is None or not _same_file(now, st):
        raise Fail("source")
    if not records.unlink_retry(src, budget_s=10.0) and os.path.lexists(src):
        raise PermissionError("the source is held open")


class _Mover:
    def __init__(self, raw: Path, dest: Path, arch: Path):
        self.raw, self.dest, self.arch = raw, dest, arch
        self.preds = dest / PREDS
        self.dest_manifest, self.local_manifest = self.preds / MANIFEST, arch / LOCAL_MANIFEST
        self.dm: dict[str, dict] = {}
        self.lm: dict[str, dict] = {}

    def open_manifests(self) -> None:
        if not os.path.lexists(self.preds):
            os.mkdir(self.preds)
        if not _real_dir(self.preds):
            raise Fail("dest tree")
        self.dm = _manifest(self.dest_manifest, owner=True)
        self.lm = _manifest(self.local_manifest, owner=True)

    def close(self) -> None:
        for p in (self.dest_manifest, self.local_manifest):
            records.close_jsonl(p)

    def move(self, rel: str, src: Path) -> int:
        """Move one file (steps a-e of the module docstring); returns its size."""
        st = _real_file(src)
        if st is None:
            raise Fail("source")
        dst = _dest_file(self.preds, rel, create=True)
        part = dst.with_name(dst.name + ".part")
        for p in (dst, part):
            if os.path.lexists(p) and _real_file(p) is None:
                raise Fail("dest tree")
        entry = self.dm.get(rel)
        have = _real_file(dst)
        if entry is not None and have is not None and have.st_size == entry["size"]:  # (a)
            # a mismatch keeps both: this copy was verified before, so a person looks
            n, sha = _sha_source(src, st)
            if (n, sha) != (entry["size"], entry["sha256"]):
                raise Fail("verify", _mismatch("a", rel, (n, sha), entry=entry))
            dev = read_device(dst)
            if dev != (n, sha):
                raise Fail("verify", _mismatch("a", rel, (n, sha), dev=dev, entry=entry))
            _append(self.local_manifest, self.lm, entry)
            _delete_source(src, st)
            return n
        n, sha = _copy(src, st, part)  # (b)
        _fault("after_part", part)
        _replace(part, dst)
        _fault("after_replace", dst)
        dev = read_device(dst)
        if dev != (n, sha):  # (c)
            records.unlink_retry(dst, budget_s=10.0)  # the bad copy just written (a later run overwrites it if held)
            raise Fail("verify", _mismatch("c", rel, (n, sha), dev=dev))
        entry = {"rel": rel, "size": n, "sha256": sha, "verified_utc": records.utc_now()}  # (d)
        _append(self.dest_manifest, self.dm, entry)
        _fault("after_dest_manifest", dst)
        _append(self.local_manifest, self.lm, entry)
        _fault("after_manifest", dst)
        _delete_source(src, st)  # (e)
        return n


def _status(arch: Path, state: str) -> None:
    """status.json: state, updated_utc, and pid plus creation time (``records.self_identity``, as the runner's)."""
    records.write_json(arch / STATUS, {"state": state, "updated_utc": records.utc_now(), **records.self_identity()},
                       arch)


def _keep() -> frozenset[tuple[str, str]]:
    try:
        keep = keep_loops()
    except Exception:
        raise Fail("keep set", traceback.format_exc()) from None
    if not keep:
        raise Fail("keep set")
    return frozenset(keep)


def _move_all(a, raw: Path, dest: Path, arch: Path) -> str:
    if not _marker_ok(dest):
        raise Fail("marker")
    rule = check_volumes(dest, raw)
    if rule is not None:
        raise Fail(rule)
    why = live_reason(raw)
    if why is not None:
        raise Fail("live runner", why)
    keep = _keep()
    items = eligible(raw, keep)
    if not items:
        return OK_NOTHING
    limit = a.limit_gb * GB if a.limit_gb is not None else None
    total = sum(st.st_size for _, _, st in items)
    if _free_bytes(dest) < (total if limit is None else min(total, limit)) + MARGIN_BYTES:
        raise Fail("dest space")
    why = live_reason(raw)  # again: the keep set and the scan above can take a minute or more
    if why is not None:
        raise Fail("live runner", why)
    mover = _Mover(raw, dest, arch)
    try:
        mover.open_manifests()
        start = last_status = last_check = _clock()
        moved = 0
        for i, (rel, src, _) in enumerate(items):
            if i:
                now = _clock()
                if limit is not None and moved >= limit:
                    return OK_SIZE
                if a.max_minutes is not None and now - start >= 60.0 * a.max_minutes:
                    return OK_TIME
                if now - last_check >= RECHECK_EVERY_S:
                    why = live_reason(raw)
                    if why is not None:
                        raise Fail("live runner", why)
                    last_check = now
                if now - last_status >= STATUS_EVERY_S:
                    _status(arch, "running")
                    last_status = now
            moved += mover.move(rel, src)
        return OK_ALL
    finally:
        mover.close()


def _preds(a, raw: Path, dest: Path) -> str:
    if not raw.is_dir():
        raise Fail("raw tree")
    arch = raw / ARCHIVE
    arch.mkdir(exist_ok=True)
    lock = arch / LOCK
    if not records.take_lock(lock, purpose="disk archive"):
        raise Fail("busy")
    try:
        _status(arch, "running")
        try:
            line = _move_all(a, raw, dest, arch)
        except BaseException:
            with contextlib.suppress(Exception):
                _status(arch, "failed")
            raise
        _status(arch, "finished")
        return line
    finally:
        records.release_lock(lock)


def _init(a, raw: Path, dest: Path) -> str:
    rule = check_volumes(dest, raw)
    if rule is not None:
        raise Fail(rule)
    marker = dest / MARKER
    if os.path.lexists(marker):
        raise Fail("marker exists")
    dest.mkdir(parents=True, exist_ok=True)
    rec = {"volume_uuid": str(uuid.uuid4()), "created_utc": records.utc_now(), "purpose": PURPOSE}
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0))
    except FileExistsError:
        raise Fail("marker exists") from None
    with os.fdopen(fd, "wb") as f:
        f.write((json.dumps(rec, indent=1) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    return OK_INIT


def _verify(a, raw: Path, dest: Path) -> str:
    if not _marker_ok(dest):
        raise Fail("marker")
    preds = dest / PREDS
    path = preds / MANIFEST
    if not os.path.lexists(path):
        return OK_VERIFIED  # nothing archived yet
    if not _real_dir(preds) or _real_file(path) is None:
        raise Fail("dest tree")
    for rel, e in sorted(_manifest(path, owner=False).items()):
        try:
            dst = _dest_file(preds, rel, create=False)
        except FileNotFoundError:
            raise Fail("verify") from None
        if _real_file(dst) is None:
            raise Fail("dest tree" if os.path.lexists(dst) else "verify")
        if read_device(dst) != (e["size"], e["sha256"]):
            raise Fail("verify")
    return OK_VERIFIED


# the CLI ---------------------------------------------------------------------------------------------------------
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


def _parser() -> _Parser:
    ap = _Parser(prog="analysis.disk_archive", add_help=False, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    for name in ("init", "preds", "verify"):
        sub.add_parser(name, add_help=False, allow_abbrev=False).add_argument("--dest", required=True)
    p = sub.choices["preds"]
    p.add_argument("--raw", default=None)
    p.add_argument("--max-minutes", type=_positive, default=None)
    p.add_argument("--limit-gb", type=_positive, default=None)
    return ap


def _log(raw: Path, text: str) -> None:
    """Append to <raw>/archive/disk_archive.log (never printed); a log that cannot be written is let go."""
    try:
        arch = Path(raw) / ARCHIVE
        arch.mkdir(parents=True, exist_ok=True)
        with open(arch / LOG, "a", encoding="utf-8") as f:
            f.write(f"--- {records.utc_now()} pid {os.getpid()}\n{text.rstrip()}\n")
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    out = sys.stdout
    buf = io.StringIO()
    raw, detail = Path(DEFAULT_RAW), None
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            a = _parser().parse_args(argv)
            raw_arg = getattr(a, "raw", None)
            if raw_arg == "":
                raise Fail("arguments")
            raw = Path(raw_arg).absolute() if raw_arg is not None else Path(DEFAULT_RAW)
            dest = Path(a.dest).absolute()
            line1 = {"init": _init, "preds": _preds, "verify": _verify}[a.cmd](a, raw, dest)
        except Fail as e:
            line1, detail = f"FAIL: {e.rule}", e.detail
        except BaseException as e:
            line1, detail = f"FAIL: error {type(e).__name__}", traceback.format_exc()
    if detail is not None or buf.getvalue():  # every Fail's detail (and any stray output) goes to the log only
        _log(raw, "\n".join(x for x in (line1, detail, buf.getvalue()) if x))
    print(line1, file=out)  # exactly one line: no free-space figure (blinding)
    out.flush()
    return 0 if line1.startswith("ok: ") else 1


if __name__ == "__main__":
    sys.exit(main())
