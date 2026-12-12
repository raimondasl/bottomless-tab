# Re-derivation comparison

Tokens: 49

| Group | miss | not computed | pass |
|---|---|---|---|
| loop-aggregates | 7 | 11 | 31 |

## Not passed

- `C23.loops` (loop-aggregates, E): not computed; printed 24, second None; set k300: none of its runs was read by the loop reader (m2-k300)
- `C23.trunc` (loop-aggregates, E): not computed; printed 2, second None; set k300: none of its runs was read by the loop reader (m2-k300)
- `C78.glm_fail` (loop-aggregates, E): not computed; printed 0.129, second None; set glm: none of its runs was read by the loop reader (m3-second-proposer)
- `C78.glm_no_code` (loop-aggregates, E): not computed; printed 547, second None; set glm: none of its runs was read by the loop reader (m3-second-proposer)
- `C78.glm_timeout` (loop-aggregates, E): not computed; printed 0.030, second None; set glm: none of its runs was read by the loop reader (m3-second-proposer)
- `C78.real_fail` (loop-aggregates, E): miss; printed 0.038, second 0.037
- `C78.real_loops` (loop-aggregates, E): miss; printed 240, second 60
- `C78.real_timeout` (loop-aggregates, E): miss; printed 0.006, second 0.005
- `C85.c5f0f3_config` (loop-aggregates, E): not computed; printed 240, second None; run m2-c5-f0f3: none of its runs was read by the loop reader (m2-c5-f0f3)
- `C85.not_started` (loop-aggregates, E): miss; printed 120, second 60
- `C86.k300_trunc` (loop-aggregates, E): not computed; printed 2, second None; set k300: none of its runs was read by the loop reader (m2-k300)
- `C87.k300_ref_host` (loop-aggregates, E): not computed; printed 0.26396, second None; set k300: none of its runs was read by the loop reader (m2-k300)
- `C87.k300_ref_sandbox` (loop-aggregates, E): not computed; printed 0.26399, second None; set k300: none of its runs was read by the loop reader (m2-k300)
- `C88.impure_rate_real` (loop-aggregates, E): miss; printed 0.001, second 0.002
- `C88.impure_real` (loop-aggregates, E): miss; printed 17, second 5
- `C88.sampled_real` (loop-aggregates, E): miss; printed 2,491, second 603
- `T2.controls_trunc_2000` (loop-aggregates, E): not computed; printed 1, second None; run m2-controls: none of its runs was read by the loop reader (m2-controls)
- `T2.online_trunc_200` (loop-aggregates, E): not computed; printed 1, second None; run m3-online-confirmation: none of its runs was read by the loop reader (m3-online-confirmation)
