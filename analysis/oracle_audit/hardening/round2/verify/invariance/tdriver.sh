#!/bin/bash
# usage: tdriver.sh N PATHS PAIRS LOG   (timing, one process at a time)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
N=$1; PATHS=$2; PAIRS=$3; LOG=$4
for card in pool-000 pool-002 pool-003 pool-004 pool-006 pool-007 pool-008 pool-009 pool-010 pool-013 pool-029 pool-035; do
  for p in $PATHS; do
    echo "== $card $N $p start $(date +%T)" >> "$LOG"
    timeout 590 uv run --project "$(git rev-parse --show-toplevel)" python timing.py $card $N $p $PAIRS > /dev/null 2>> "$LOG"
    echo "== $card $N $p exit $? end $(date +%T)" >> "$LOG"
  done
done
echo "DONE" >> "$LOG"
