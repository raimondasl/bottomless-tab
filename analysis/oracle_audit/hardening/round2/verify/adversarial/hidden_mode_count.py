"""Rows, largest |dP| and rows with |dP| > 1e-9 in out_hidden_mode.txt (the audit's N1 repro rerun on round 2).

Transcribes the adversarial verifier's inline command; its output is hidden_mode_count_out.txt.
usage: uv run python hidden_mode_count.py"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
d = [float(m.group(1)) for m in re.finditer(r"\|dP\|=([0-9.e+-]+)", open(os.path.join(HERE, "out_hidden_mode.txt")).read())]
print(len(d), max(d), sum(x > 1e-9 for x in d))
