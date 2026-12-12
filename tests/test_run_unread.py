"""analysis/run_unread.py, G2's unread wrapper for decides, committed byte for byte as it ran (docs/g3-runbook.md section
3, gap 3; section 1, S5): its sha256 is the one the decisions log recorded, and, run as the operator runs it (a
process of its own, since it sets its own priority to Idle), it prints nothing, sends the child's stdout and stderr to
their files and its exit code to exit_code.txt, copies the named outputs aside with their sha256 only on exit 0, and
refuses a folder that exists. On harmless child commands (``sys.executable -c ...``) under tmp_path only."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "analysis" / "run_unread.py"
RECORDED_SHA256 = "200f78a8fc0cef73db66e50ec531ba700067a7cd973ac19c0d81be98dd253a24"  # the decisions log's
PLANTED_COUNT = 98765
PLANTED_LOOP = "pool-999-leak-d7"
IDLE_PRIORITY_CLASS = 0x40
CHILD = ("import ctypes, sys; k = ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype = ctypes.c_void_p; "
         "k.GetPriorityClass.argtypes = [ctypes.c_void_p]; "
         "sys.stdout.write('planted out {0} priority %d stdin %r' % (k.GetPriorityClass(k.GetCurrentProcess()), "
         "sys.stdin.read())); sys.stderr.write('planted err {1}'); sys.exit(int(sys.argv[1]))"
         .format(PLANTED_COUNT, PLANTED_LOOP))

windows = pytest.mark.skipif(sys.platform != "win32", reason="run_unread.py sets the priority through kernel32")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_the_committed_text_is_g2s_byte_for_byte():
    data = SCRIPT.read_bytes()
    assert sha(data) == RECORDED_SHA256
    assert b"\r" not in data and data.endswith(b")\n") and not data.endswith(b"\n\n")


def _run(tmp_path: Path, out: Path, code: int, hold: list[Path]) -> subprocess.CompletedProcess:
    argv = [sys.executable, str(SCRIPT), "--out-dir", str(out), *[x for f in hold for x in ("--hold", str(f))], "--",
            sys.executable, "-c", CHILD, str(code)]
    return subprocess.run(argv, cwd=tmp_path, capture_output=True, timeout=300)


def _outputs(tmp_path: Path) -> list[Path]:
    files = []
    for run, name in (("m3-real-judge", "results.jsonl"), ("m3-real-judge", "decisions.jsonl"),
                      ("m3-real-occam", "decisions.meta.json")):
        p = tmp_path / "gates" / run / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"{run} {name} {PLANTED_COUNT}\n", encoding="utf-8")
        files.append(p)
    return files


@windows
def test_on_exit_0_the_console_is_captured_and_the_outputs_held_with_their_sha256(tmp_path):
    files = _outputs(tmp_path)
    out = tmp_path / "raw" / "decide-real-judge"
    p = _run(tmp_path, out, 0, files)
    assert (p.returncode, p.stdout, p.stderr) == (0, b"", b"")  # it prints nothing
    # the child runs at Idle, inherited, with stdin from the null device
    want = f"planted out {PLANTED_COUNT} priority {IDLE_PRIORITY_CLASS} stdin ''"
    assert (out / "stdout.txt").read_bytes() == want.encode()
    assert (out / "stderr.txt").read_bytes() == f"planted err {PLANTED_LOOP}".encode()
    assert (out / "exit_code.txt").read_text(encoding="utf-8") == "0\n"
    for f in files:
        assert (out / "hold" / f.parent.name / f.name).read_bytes() == f.read_bytes()
    assert (out / "hold" / "SHA256SUMS").read_text(encoding="utf-8") == "".join(
        f"{sha(f.read_bytes())}  {f.as_posix()}\n" for f in files)
    assert sorted(x.name for x in out.iterdir()) == ["exit_code.txt", "hold", "stderr.txt", "stdout.txt"]


@windows
def test_a_non_zero_exit_copies_nothing(tmp_path):
    files = _outputs(tmp_path)
    out = tmp_path / "raw" / "decide-real-occam"
    p = _run(tmp_path, out, 3, files)
    assert (p.returncode, p.stdout, p.stderr) == (0, b"", b"")
    assert (out / "exit_code.txt").read_text(encoding="utf-8") == "3\n"
    assert (out / "stderr.txt").read_bytes() == f"planted err {PLANTED_LOOP}".encode()
    assert not (out / "hold").exists()
    assert sorted(x.name for x in out.iterdir()) == ["exit_code.txt", "stderr.txt", "stdout.txt"]


@windows
def test_exit_0_without_hold_files_writes_no_hold_folder(tmp_path):
    out = tmp_path / "raw" / "decide-plain"
    p = _run(tmp_path, out, 0, [])
    assert (p.returncode, p.stdout, p.stderr) == (0, b"", b"")
    assert (out / "exit_code.txt").read_text(encoding="utf-8") == "0\n" and not (out / "hold").exists()


@windows
def test_a_folder_that_exists_is_refused_and_left_as_it_was(tmp_path):
    out = tmp_path / "raw" / "decide-real-judge"
    out.mkdir(parents=True)
    (out / "kept.txt").write_text("kept\n", encoding="utf-8")
    p = _run(tmp_path, out, 0, _outputs(tmp_path))
    assert p.returncode == 1 and p.stdout == b"" and b"exists: one run per folder" in p.stderr
    assert sorted(x.name for x in out.iterdir()) == ["kept.txt"]  # the child never ran
