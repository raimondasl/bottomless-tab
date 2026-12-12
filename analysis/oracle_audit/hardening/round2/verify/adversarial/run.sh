#!/bin/bash
# usage: run.sh script.py out.txt [args]   (paths relative to the repo root)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
s=$1; o=$2; shift 2
cd "$(git rev-parse --show-toplevel)"
start=$(date +%s)
uv run python "$s" "$@" > "$o" 2>&1
echo "EXIT $? after $(( $(date +%s) - start )) s" >> "$o"
