#!/bin/bash
# Round 2-b reruns of the round-2 adversarial scripts (verify/adversarial/new/), outputs in r2/. Run from the repo root.
R=analysis/oracle_audit/hardening/round2
N=$R/verify/adversarial/new
O=$R/verify-b/adversarial/r2
run=$R/verify-b/adversarial/run.sh
$run $N/conflict_sweep.py $O/out_conflict_a.txt pool-000 pool-002 pool-003 pool-004 pool-006 pool-007 &
$run $N/conflict_sweep.py $O/out_conflict_b.txt pool-008 pool-009 pool-010 pool-013 pool-029 pool-035 &
$run $N/hidden_bump.py $O/out_hidden_bump.txt &
$run $N/bump_scan.py $O/out_bump_scan.txt &
wait
$run $N/pieces_skip.py $O/out_pieces_skip.txt &
$run $N/pieces_skip2.py $O/out_pieces_skip2.txt &
$run $N/precision_floor2.py $O/out_precision_floor2.txt &
$run $N/precision_floor_pit.py $O/out_precision_floor_pit.txt &
wait
$run $N/nan_floor.py $O/out_nan_floor.txt &
$run $N/kink_cap.py $O/out_kink_cap.txt &
$run $N/comb_mixed.py $O/out_comb_mixed.txt &
$run $N/batch_abort.py $O/out_batch_abort.txt pool-000 pool-006 pool-007 pool-009 pool-035 &
wait
$run $N/sharp_fuzz.py $O/out_sharp_fuzz_0.txt 0 20 &
$run $N/sharp_fuzz.py $O/out_sharp_fuzz_300.txt 300 320 &
$run $N/mem_many.py $O/out_mem_many.txt 16 64 &
$run $N/moments_floor.py $O/out_moments_floor.txt &
wait
