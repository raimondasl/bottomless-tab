#!/bin/bash
# usage: tdriver2.sh N PATH PAIRS LOG CARD...   (timing, one process at a time)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
N=$1; P=$2; PAIRS=$3; LOG=$4; shift 4
for card in "$@"; do
  echo "== $card $N $P start $(date +%T)" >> "$LOG"
  timeout 590 uv run --project "$(git rev-parse --show-toplevel)" python timing.py $card $N $P $PAIRS > /dev/null 2>> "$LOG"
  echo "== $card $N $P exit $? end $(date +%T)" >> "$LOG"
done
echo "DONE" >> "$LOG"
