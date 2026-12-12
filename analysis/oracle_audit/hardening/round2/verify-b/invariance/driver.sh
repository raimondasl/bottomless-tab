#!/bin/bash
# usage: driver.sh SCRIPT N PATHS EXTRA LOG [CARDS...]   one process per card and path, sequential
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
SCRIPT=$1; N=$2; PATHS=$3; EXTRA=$4; LOG=$5; shift 5
CARDS="$@"
[ -z "$CARDS" ] && CARDS="pool-000 pool-002 pool-003 pool-004 pool-006 pool-007 pool-008 pool-009 pool-010 pool-013 pool-029 pool-035"
for card in $CARDS; do
  for p in $PATHS; do
    echo "== $SCRIPT $card $N $p start $(date +%T)" >> "$LOG"
    timeout 590 uv run --project "$(git rev-parse --show-toplevel)" python $SCRIPT $card $N $p $EXTRA > /dev/null 2>> "$LOG"
    echo "== $SCRIPT $card $N $p exit $? end $(date +%T)" >> "$LOG"
  done
done
echo "DONE" >> "$LOG"
