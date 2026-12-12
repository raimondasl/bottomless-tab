"""Run one command unread, as the researcher approved for the 285H's decides (#67, 2026-11-01 21:09 UTC): at Idle,
stdout and stderr to gitignored files nobody opens, the exit code to a file; on exit 0, each named output file copied
aside at once into <out-dir>/hold/<its folder>/ with its sha256 in <out-dir>/hold/SHA256SUMS, kept local. Prints
nothing.

    python run_unread.py --out-dir results/raw/g2-285h/<name> [--hold FILE ...] -- <command ...>
"""
import argparse
import ctypes
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    argv = sys.argv[1:]
    cmd = argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--hold", action="append", default=[], type=Path)
    a = ap.parse_args(argv[:argv.index("--")])
    out = a.out_dir
    if out.exists():
        raise SystemExit(f"{out} exists: one run per folder")
    out.mkdir(parents=True)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x40)  # IDLE_PRIORITY_CLASS; children inherit it
    with open(out / "stdout.txt", "wb") as so, open(out / "stderr.txt", "wb") as se:
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=so, stderr=se).returncode
    if rc == 0 and a.hold:
        sums = []
        for f in a.hold:
            dest = out / "hold" / f.parent.name / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            before = sha(f)
            shutil.copyfile(f, dest)
            if sha(dest) != before or sha(f) != before:
                rc = 90  # the copy differs or the file changed while it was copied
            sums.append(f"{before}  {f.as_posix()}")
        (out / "hold" / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (out / "exit_code.txt").write_text(f"{rc}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
