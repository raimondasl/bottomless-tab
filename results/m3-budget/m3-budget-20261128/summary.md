# M3's budget projection: m3-budget-20261128

Planning arithmetic for piece 4 (M3's spend), PREREG section 5.5's budget rule and the whole-plan disk line. It reads spend rows, run configs and record sizes only, plus the GLM-5.3 pilot's session start and the N100's free disk: no loop record, score, label, gate reading or estimand. Made by `analysis/m3_budget.py`.

## In plain words

- **M3 is expected to cost $123.77** at the cost per loop already measured: $111.05 for the 540 loops of its four blocks and $12.72 for the paid gate calls on real data and the strategy audit.
- **PREREG section 5.5's rule does not fire**: M3's projection, $237.25 with M3's recorded $113.48, is below its $250.00 cap. GLM-5.3 is read at its measured $1.01 per loop at effort low (Decision B: $1.01).
- **Piece 4.** The approved pieces before it ($250.00) have $-55.72 left after the recorded $272.71 and the approved M2 items still to spend ($33.02: K = 300 and the strategy tagging). M3 needs $179.49 beyond that, so piece 4, approved at $181.00 on 2026-11-11, covers it; the rest is headroom for the spend guard, not expected spend.
- **PREREG section 9.7's drop order takes no step**: M3 is within the MVP cap's room.
- **Spend guard.** The runner reserves each loop's worst case, about $15.98 a GLM-5.3 loop and $1.04 a luna loop, so every block runs in sessions the guard fits. At piece 4 as approved GLM-5.3 runs in 31 sessions of 4 loops down to 1, each of at most its 8 loops in flight, and smaller where a session's spend has come off the room for the next or the block's loops run out; under M3's cap, whatever piece 4's size, at least 12 (at most 5 loops a session; 24 once each session's spend comes off the room). Its wall time on the 285H is estimated below per session plan.
- **Disk.** On the 285H's C: the start check reserves up to 439.9 GB for a whole block, so blocks run in sessions sized to it. Placement is the researcher's answer of 2026-11-11 (decision 1), as D2's and K = 300's: paid M3 runs on C: in sessions sized to the start check, prediction files moved to R: after each block (decisions 2026-11-09 (afternoon), item 1(d)). The N100's line is below.

## Per block (block order of 2026-11-08 (night))

| Block | Loops | $ per loop (basis) | Expected $ | Runner's reservation $ | Disk, start check GB | Disk, measured attempts GB | of it prediction files GB | Floor GB |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Bottomless-real F1 greedy (H4's input) (`m3-real-greedy.json`) | 120 (n=200: 60, n=2000: 60) | $0.11 (luna grid at the loop's n) | $12.74 | $124.38 | 40.7 | 37.9 | 31.6 | 6.3 |
| Online confirmation, the 2 gated arms (SCM) (`m3-online-confirmation.json`) | 240 (n=200: 120, n=2000: 120) | $0.11 (luna grid at the loop's n) | $25.48 | $248.75 | 439.9 | 427.9 | 400.5 | 27.4 |
| Bottomless-real online top-2 at n = 200 (`m3-real-online.json`) | 120 (n=200: 120) | $0.10 (luna grid at the loop's n) | $12.15 | $124.38 | 40.2 | 37.5 | 31.6 | 6.0 |
| Second proposer, GLM-5.3 at effort low (`m3-second-proposer.json`) | 60 (n=200: 30, n=2000: 30) | $1.01 (GLM-5.3 low, pooled) | $60.68 | $958.87 | 110.0 | 107.8 | 100.1 | 7.7 |
| **The four blocks** | 540 | | **$111.05** | $1,456.37 | 630.8 | 611.2 | 563.8 | 47.5 |

## Paid gate calls booked to M3, and the strategy audit

| Item | Source loops | Basis | Expected $ |
|---|---:|---|---:|
| the LLM judge on every accepted edit of the 120 real F1 loops | 120 | M2's judge spend over the 360 grid loops | $3.20 |
| Occam B in {0, 32} on the real loop sample | 60 | M2's Occam spend over its 180-loop sample (with its B in {16, 64} subsample, which real data does not run: leans high) | $8.78 |
| the strategy-level Occam audit (360 grid loops, B = 32, k = 3) | 360 | M2's Occam describer and reproducer cost per call | $0.74 |
| **Gate calls and audit** | | | **$12.72** |

**M3 in total: $123.77.** The audit's own worst-case reservation is $9.95; the real judge's and Occam's depend on the accepted edits, and their runners reserve them at run time (`gates.paid`).

*Sensitivity (not a projection):* GLM-5.3 at its 150-attempt cap adds $17.62 and the real-data loops at +20% add $4.98: M3 would be $146.36, above the smallest room below ($125.28).

## Caps, rooms and the three readings

- Recorded spend: $272.71 in all, $113.48 of it M3 (`results/costs.csv` at `b6dfbfa357ee`, 2,661 rows; per row the larger of list and billed).
- Approved M2 items still to spend: K = 300 $0.00 (its recorded rows $8.09); the strategy tagging $33.02 (an upper bound: every luna call of the grid and D2).

| Limit | Cap or pieces | Room for M3 | What passing it means |
|---|---:|---:|---|
| M3's cap | $250.00 | $136.52 | PREREG section 5.5's rule: stop and ask; descoping step 5 or a cap change |
| The MVP cap (PLAN section 13), less the pending M2 items | $500.00 | $194.28 | PREREG section 9.7's drop order, proposed step by step |
| The approved pieces before piece 4, plus piece 4 as approved, less the pending M2 items | $250.00 + $181.00 | $125.28 | a question of piece 4's size; no descoping |

M3's projection is $123.77; the smallest room is $125.28.

- *Section 5.5's rule* does not fire. Were it to fire, the options would be step 5 (60 -> 40 GLM-5.3 loops; M3 then $217.02) or a cap change; step 4 is not this rule's option.
- *Section 9.7's drop order* takes no step.
- *Piece 4*: $179.49 needed beyond the approved pieces before it; piece 4, approved at $181.00, covers it.
- Never cut: the C1 attack; the 12-instance F1 grid; the Bottomless-real greedy arm (m3-real-greedy); the LLM judge on real data (PREREG section 5.11).

## Sessions under the runner's spend guard

At piece 4 as approved, the room left before each block after the earlier blocks' expected spend, and the sessions the guard allows in turn: each holds the loops whose worst-case reservations fit in the room left, and the room then falls by those loops' expected spend (the guard reads the recorded spend). The lists are committed at launch from the room the runner then reports, and C:'s start check may split them further. GLM-5.3's sessions hold at most its loops in flight, so each runs in one round.

| Block | Room before it | Reservation a loop | Sessions | Loops a session |
|---|---:|---:|---:|---|
| `m3-real-greedy.json` | $125.28 | $1.04 | 1 | 120 |
| `m3-online-confirmation.json` | $111.79 | $1.04 | 3 | 107, 96, 37 |
| `m3-real-online.json` | $86.31 | $1.04 | 2 | 83, 37 |
| `m3-second-proposer.json` | $74.16 | $15.98 | 31 (not all fit) | 4 falling to 1 (4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1) |

## GLM-5.3: sessions and wall time (proposal 6)

- **The floor.** Under M3's $250 cap the room before the block is $85.40 whatever piece 4's size, so a session holds at most 5 loops at $15.98 each: at least 12 sessions even with unlimited headroom, and 24 once each session's own expected spend comes off the room before the next.
- **Headroom, not spend.** A piece 4 of at least $192.20 would let every session hold the block's 8 loops in flight: 24 sessions. The expected spend is the same.
- **The wall-time basis.** The pilot's 4 loops ran in one session on the N100 at factor 1 (4 in flight on 3 slots): 10.6 h, 10.9 h, 11.1 h, 11.3 h of wall time and 6.6, 6.7, 7.2, 6.9 CPU core-hours a loop. On the 285H (factor 0.292) a loop is estimated at 5.9-6.4 h (the wall time less the CPU hours, plus the CPU hours x 0.292), at most 11.3 h (the pilot's own, no speed-up). 8 loops at once keep about 2.6 of the 285H's 6 slots busy on average, so a session of up to 8 loops takes one round of a loop's wall time.

| Session plan | Sessions | Rounds | Wall time, estimate | At most |
|---|---:|---:|---:|---:|
| piece 4 at $181.00 (the guard's sessions above) | 31 | 31 | 183-197 h (7.6-8.2 days) | 350 h (14.6 days) |
| M3's cap alone, sessions as large as the guard allows | 24 | 24 | 142-153 h (5.9-6.4 days) | 271 h (11.3 days) |
| M3's cap alone, sessions of at most 8 loops (the block's loops in flight) | 24 | 24 | 142-153 h (5.9-6.4 days) | 271 h (11.3 days) |

The gaps between sessions are not in these figures, nor is any wait for the 285H. Within the block the sessions run back to back, and its cost rows go in one PR at its end (the researcher's answer of 2026-11-11, decision 2).

## The whole-plan disk line

The figures are the runner's own formula (`runner.projected_bytes`), not measurements.

**The 285H** (live free space is not read on either drive: results/decisions.md, 2026-11-09 (afternoon), until the mover has run, disk outcomes are reported as pass or refuse).
- **C: (paid runs).** Placement, the researcher's answer of 2026-11-11 (decision 1), as D2's and K = 300's: paid M3 runs on C: in sessions sized to the start check, prediction files moved to R: after each block (decisions 2026-11-09 (afternoon), item 1(d), "M3 is placed the same way"; the before-M3 amendment draft, which read it as junctions to the archive drive, is changed to match). The runner's start check reads C: and refuses a session unless free space covers the session's projection, the live runners' projections and the 30 GB floor. A whole block's start reservation is 40.7 GB (m3-real-greedy.json, 0.3 GB a loop), 439.9 GB (m3-online-confirmation.json, 1.8 GB a loop), 40.2 GB (m3-real-online.json, 0.3 GB a loop), 110.0 GB (m3-second-proposer.json, 1.8 GB a loop). K = 300's and D2's records also sit on C: (item 1(b)), at most 150.1 GB (K = 300, 24 loops) and 74.3 GB (D2, 40 loops) by the start check's formula for each whole block, 120.2 and 66.8 GB of it prediction files, until the mover moves those. The real-data judge's and Occam's records, at most 4.2 GB, also sit on C: (Claude's placement, the M3 runbook). The starter caches and the real-data streams are not counted.
- **R: (the archive drive, 2,000.0 GB).** M3's prediction files, at most 563.8 GB by the formula at the measured attempts (an upper bound under prefix scoring, where only stage-B proposals keep one), beside M2's moved prediction files (270.0-370.0 GB) and the kept controls (420.0-613.0 GB), both the record's planning estimates: 1,253.8-1,546.8 GB, within its size. With D2's and K = 300's prediction files moved there too (66.8 and 120.2 GB by the start check's formula): 1,440.7-1,733.7 GB, within its size.

**The N100 (C:).** Its share of the remaining plan, by formula (accepted edits bounded by K a loop; no acceptance count is read):

| Item | GB |
|---|---:|
| the 60 sampled real F1 loops' records, copied off the 285H (the replays read them) | 0.3 (text) / 3.2 (all but prediction files) |
| fresh-seed replay (k = 3) and training CV on the 60-loop real sample: at most K + 1 train.py a loop | 2.3 |
| the grid's 360 and D2's 40 loops' records, copied off the 285H for the tagging and the audit (D2 at its attempt cap) | 1.8 (text) / 112.2 (all but prediction files) |
| the strategy tagging's records (41,503 calls at most) | 1.7 |
| the strategy audit's records (its reproductions scored on the full stream, a bound) | 4.7 |
| **Need, text-only copies / full copies** | **10.7 / 124.1** |

Free on the N100's C: when this record was made: 140.8 GB, less the runner's 30 GB floor: 110.8 GB. With text-only copies the need fits; copying everything but the prediction files does not, so Claude proposes that the copies off the 285H take the text files only (the code, replies and records the tagging, the audit, the replays and the judge read), not the score arrays.

- Not counted on the N100: the draw streams a gate session holds while it runs (released at its end unless kept), Docker images, the TabICL anchor's outputs, and the M2 records already there (in the free space as read).
- Not counted anywhere: the gated loops' gate-unit files (a few kB a unit).

## The measured bases

| Basis | Rows | Loops | $ | $ per loop | Calls per loop |
|---|---:|---:|---:|---:|---:|
| gpt-6-luna, F1 grid, n = 200 | 126 | 120 | $12.15 | $0.1013 | 103.5 |
| gpt-6-luna, F1 grid, n = 2000 | 125 | 120 | $13.33 | $0.1111 | 103.6 |
| gpt-6-luna, F1 grid, n = 20000 | 127 | 120 | $13.70 | $0.1141 | 103.9 |
| GLM-5.3 at low, its pilot (both n) | 4 | 4 | $4.05 | $1.0113 | 116.2 |
| GLM-5.3 at low, its pilot, n = 200 | 2 | 2 | $2.02 | $1.0093 | 119.5 |
| GLM-5.3 at low, its pilot, n = 2000 | 2 | 2 | $2.03 | $1.0134 | 113.0 |

The grid's pooled cost per loop is $0.1088 (K = 300's basis). The M2 loop sample holds 180 of the 360 grid loops; the real one 60 of the 120 real F1 loops.

## Notes

- Decision C's figures in the amendment draft (87-140 GB; 1.1-1.4 TB) are superseded by this record's upper bound.
- Earlier versions, none merged: this record's first version counted the real-data judge and Occam on the N100 and copied all 120 real F1 loops' records there; m3-budget-20261111b read piece 4 as proposed ($100), the placement as pending and GLM-5.3's sessions as large as the guard allows; and m3-budget-20261111 cited item 1(b) for the placement, had no N100 line and counted GLM-5.3's sessions as 60 loops over the first session's size.
- The placement of M3's records on the 285H is the researcher's answer of 2026-11-11 (decision 1); the configs say the same.

## What this does not show

- The real-data loops' own cost per loop: none has run. Their prompts carry a longer data summary (up to 54 columns), so their cost per loop may differ from the SCM grid's; it is not measured (the sensitivity line above takes +20%).
- GLM-5.3's cost on the 285H at 0.292 and on the six instances: its $1.01 comes from 4 loops on the N100 at factor 1, on two other instances, full-scored there. The block's first loops are read against P4's cost bar.
- The gate calls' cost on real data: M2's judge and Occam spend per source loop is carried over; real accepted edits per loop may differ from the grid's. Their rates include M2's judge and Occam pilot rows.
- The strategy audit's cost per call comes from M2's edit-level Occam calls; its describer sees the whole starter-to-incumbent diff, so its calls may be longer.
- Compute: CPU is $0 (no rented compute) and is not projected here; time is estimated for GLM-5.3's block only, from 4 pilot loops on another machine.
- Calls of unknown cost stay at their worst-case price in the rows, so the measured figures lean high.
- The disk figures are formulas, not measurements, and the archive figures beside M3's are the record's estimates.
