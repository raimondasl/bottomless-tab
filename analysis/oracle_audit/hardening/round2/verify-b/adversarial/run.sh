#!/bin/bash
# usage: run.sh <script.py> <out.txt> [args...]   (paths relative to the repo root)
# runs single-threaded with the repo's uv project
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
s=$1; o=$2; shift 2
start=$(date +%s)
cd "$(git rev-parse --show-toplevel)" && uv run python "$s" "$@" > "$o" 2>&1
rc=$?
echo "# exit=$rc wall=$(( $(date +%s) - start ))s" >> "$o"
