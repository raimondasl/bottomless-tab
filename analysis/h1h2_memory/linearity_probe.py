"""Linearity check of record_probe.at_scale: the same kind at 4x the loops (no real record is read).

    uv run python <this> <workdir> <loops> <kind>
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_probe import at_scale  # noqa: E402

print(json.dumps(at_scale(Path(sys.argv[1]) / "files", int(sys.argv[2]), sys.argv[3])))
