#!/bin/bash
# usage: driver2.sh N PATH REPS LOG CARD...   (one process per card)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
N=$1; P=$2; REPS=$3; LOG=$4; shift 4
for card in "$@"; do
  echo "== $card $N $P start $(date +%T)" >> "$LOG"
  timeout 590 uv run --project "$(git rev-parse --show-toplevel)" python inv.py $card $N $P $REPS > /dev/null 2>> "$LOG"
  echo "== $card $N $P exit $? end $(date +%T)" >> "$LOG"
done
echo "DONE" >> "$LOG"
