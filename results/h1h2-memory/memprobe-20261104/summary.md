# The H1/H2 run's memory estimate (memprobe-20261104)

Written by `analysis/h1h2_memory/summarize.py` from the measurements in this folder and the loop and attempt counts of `harness/configs/m2-f1-grid.json` and `harness/configs/m2-controls.json`. Synthetic data, measured on the N100 on 2026-11-04 (`meta.json`).

```text
counts from the configs: 1,560 loops, 235,560 records, 54,000 luna attempts; call records per luna attempt: 6 (worst, the retry cap), 1 (typical)

== dry runs (wrapper, job object) ==
B=   200: exit 0, stderr 0 B, wall 82.7 s, job peak commit 1072.0 MiB, python peak commit 987.7, python peak WS 939.1, sampled tree WS 972.0
B=  2000: exit 0, stderr 0 B, wall 62.3 s, job peak commit 1078.4 MiB, python peak commit 995.1, python peak WS 948.1, sampled tree WS 981.4
B= 20000: exit 0, stderr 0 B, wall 92.8 s, job peak commit 1153.7 MiB, python peak commit 1111.7, python peak WS 1063.8, sampled tree WS 1046.3
check on dry-mem-b20000: exit 0, stderr 0, wall 3.1 s, job 61.4, python 19.2, WS 24.5
check on inflated worst tree: exit 0, job 66.2, python 23.9, WS 27.8

== phases on the synthetic dry-run tree (loadprobe --chain, B=20000) ==
imports 75.7; load_run +841.7 for 608 loops / 67408 records (12.79 KiB/record, 110.9 records/loop); chain to rows +8.0; B=20000 calls: peak +161.9 over rows
dry run B=20000 python peak minus probe peak: 24.4
B-dependent: python peak B=2000 - B=200 = 7.4; B=20000 - B=200 = 124.0 (6.41 KiB per replicate)

== phases on the inflated worst-shaped tree (loadprobe --chain, B=20000) ==
load_run +2851.8 retained (peak during load 3037.3) for 67408 records + 237768 ledger; chain +7.3; B=20000 peak +194.4 over rows

== load_run on real-shaped trees (all 1,560 config loops in partition; every N-th generated, 151 records) ==
worst    every 40:   39 loops,   5889 records,   8100 ledger; load +187.6 MiB retained, +189.8 peak
worst    every  8:  195 loops,  29445 records,  40500 ledger; load +911.4 MiB retained, +913.7 peak
worst    every  4:  390 loops,  58890 records,  81000 ledger; load +1817.5 MiB retained, +1819.7 peak
  fit: 5.3 + 4.6467 MiB/loop; predicts every-40 186.5 (measured 187.6); all 1,560 loops: 7254.1 MiB = 7.08 GiB
typical  every 40:   39 loops,   5889 records,   1350 ledger; load +116.0 MiB retained, +118.2 peak
typical  every  8:  195 loops,  29445 records,   6750 ledger; load +555.3 MiB retained, +557.5 peak
typical  every  4:  390 loops,  58890 records,  13500 ledger; load +1108.2 MiB retained, +1110.4 peak
  fit: 2.4 + 2.8354 MiB/loop; predicts every-40 113.0 (measured 116.0); all 1,560 loops: 4425.6 MiB = 4.32 GiB
ledger worst: 6.08 KiB/entry retained -> 324000 entries 1922.8 MiB; transient (peak-retained) at 81000: 238.7
ledger typical: 4.53 KiB/entry retained -> 54000 entries 238.8 MiB; transient (peak-retained) at 13500: 22.5
records part worst: 5331.3 MiB for 235,560 records = 23.18 KiB/record (synthetic 12.79)
records part typical: 4186.8 MiB for 235,560 records = 18.20 KiB/record (synthetic 12.79)

== real-run estimate (python process, then the job: + uv and the venv launcher) ==
typical : python 4728 MiB (4.62 GiB); job 4770 MiB (4.66 GiB); factor on the synthetic load: 5.26
worst   : python 7557 MiB (7.38 GiB); job 7599 MiB (7.42 GiB); factor on the synthetic load: 8.62
WS/commit of the python process: dry B=20000 0.957; inflated 0.991
```
