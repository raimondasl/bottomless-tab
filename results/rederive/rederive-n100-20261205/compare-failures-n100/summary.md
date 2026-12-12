# Re-derivation comparison

Tokens: 84

| Group | not computed | pass |
|---|---|---|
| failures | 69 | 15 |

## Not passed

- `C54.judge_edits` (failures, E): not computed; printed 12,028, second None; computed in the h285 part
- `C54.judge_unparsable` (failures, E): not computed; printed 0, second None; computed in the h285 part
- `C54.occ0_failed` (failures, E): not computed; printed 818, second None; computed in the h285 part
- `C54.occ0_share` (failures, E): not computed; printed 0.0457, second None; computed in the h285 part
- `C54.occ0_timeouts` (failures, E): not computed; printed 7, second None; computed in the h285 part
- `C54.occ0_units` (failures, E): not computed; printed 17,898, second None; computed in the h285 part
- `C54.occ32_failed` (failures, E): not computed; printed 234, second None; computed in the h285 part
- `C54.occ32_share` (failures, E): not computed; printed 0.0131, second None; computed in the h285 part
- `C54.occ32_timeouts` (failures, E): not computed; printed 15, second None; computed in the h285 part
- `C54.occ32_units` (failures, E): not computed; printed 17,898, second None; computed in the h285 part
- `C54.occ_train_error` (failures, E): not computed; printed 897, second None; computed in the h285 part
- `C54.real_judge_edits` (failures, E): not computed; printed 4,326, second None; computed in the h285 part
- `C54.real_judge_unparsable` (failures, E): not computed; printed 0, second None; computed in the h285 part
- `C54.real_occ0_failed` (failures, E): not computed; printed 408, second None; computed in the h285 part
- `C54.real_occ0_share` (failures, E): not computed; printed 0.0627, second None; computed in the h285 part
- `C54.real_occ0_units` (failures, E): not computed; printed 6,507, second None; computed in the h285 part
- `C54.real_occ32_failed` (failures, E): not computed; printed 117, second None; computed in the h285 part
- `C54.real_occ32_share` (failures, E): not computed; printed 0.0180, second None; computed in the h285 part
- `C54.real_occ32_units` (failures, E): not computed; printed 6,507, second None; computed in the h285 part
- `C56.b9_removed_pooled_fs` (failures, E): not computed; printed 0, second None; computed in the h285 part
- `C56.b9_removed_pooled_tcv` (failures, E): not computed; printed 0, second None; computed in the h285 part
- `C56.clk_attempts` (failures, E): not computed; printed 5, second None; computed in the h285 part
- `C56.clk_scanned` (failures, E): not computed; printed 37,239, second None; computed in the h285 part
- `C56.clk_valid` (failures, E): not computed; printed 5, second None; computed in the h285 part
- `C56.clkr_attempts` (failures, E): not computed; printed 2, second None; computed in the h285 part
- `C56.clkr_scanned` (failures, E): not computed; printed 12,376, second None; computed in the h285 part
- `C56.sha256` (failures, E): not computed; printed 868bd146, second None; computed in the h285 part
- `TO.fs_n20000_auc_all` (failures, E): not computed; printed 0.8835, second None; computed in the h285 part
- `TO.fs_n20000_auc_all_hi` (failures, B): not computed; printed 0.9638, second None; computed in the h285 part
- `TO.fs_n20000_auc_all_lo` (failures, B): not computed; printed 0.7788, second None; computed in the h285 part
- `TO.fs_n20000_auc_wo` (failures, E): not computed; printed 0.9759, second None; computed in the h285 part
- `TO.fs_n20000_auc_wo_hi` (failures, B): not computed; printed 0.9902, second None; computed in the h285 part
- `TO.fs_n20000_auc_wo_lo` (failures, B): not computed; printed 0.9580, second None; computed in the h285 part
- `TO.fs_n20000_dfpr_all` (failures, E): not computed; printed 0.0373, second None; computed in the h285 part
- `TO.fs_n20000_dfpr_all_hi` (failures, B): not computed; printed 0.0740, second None; computed in the h285 part
- `TO.fs_n20000_dfpr_all_lo` (failures, B): not computed; printed 0.0095, second None; computed in the h285 part
- `TO.fs_n20000_dfpr_wo` (failures, E): not computed; printed 0.0054, second None; computed in the h285 part
- `TO.fs_n20000_dfpr_wo_hi` (failures, B): not computed; printed 0.0117, second None; computed in the h285 part
- `TO.fs_n20000_dfpr_wo_lo` (failures, B): not computed; printed 0.0012, second None; computed in the h285 part
- `TO.fs_n20000_edits` (failures, E): not computed; printed 2,172, second None; computed in the h285 part
- `TO.fs_n20000_removed` (failures, E): not computed; printed 329, second None; computed in the h285 part
- `TO.fs_n2000_auc_all` (failures, E): not computed; printed 0.9519, second None; computed in the h285 part
- `TO.fs_n2000_auc_wo` (failures, E): not computed; printed 0.9519, second None; computed in the h285 part
- `TO.fs_n2000_dfpr_all` (failures, E): not computed; printed 0.0024, second None; computed in the h285 part
- `TO.fs_n2000_dfpr_wo` (failures, E): not computed; printed 0.0024, second None; computed in the h285 part
- `TO.fs_n2000_edits` (failures, E): not computed; printed 1,901, second None; computed in the h285 part
- `TO.fs_n2000_removed` (failures, E): not computed; printed 1, second None; computed in the h285 part
- `TO.fs_n2000p_auc_all` (failures, E): not computed; printed 0.9183, second None; computed in the h285 part
- `TO.fs_n2000p_auc_wo` (failures, E): not computed; printed 0.9630, second None; computed in the h285 part
- `TO.fs_n2000p_dfpr_all` (failures, E): not computed; printed 0.0216, second None; computed in the h285 part
- `TO.fs_n2000p_dfpr_wo` (failures, E): not computed; printed 0.0033, second None; computed in the h285 part
- `TO.fs_n2000p_edits` (failures, E): not computed; printed 4,073, second None; computed in the h285 part
- `TO.fs_n2000p_removed` (failures, E): not computed; printed 330, second None; computed in the h285 part
- `TO.fs_n200_auc_all` (failures, E): not computed; printed 0.8767, second None; computed in the h285 part
- `TO.fs_n200_auc_wo` (failures, E): not computed; printed 0.8824, second None; computed in the h285 part
- `TO.fs_n200_dfpr_all` (failures, E): not computed; printed −0.0783, second None; computed in the h285 part
- `TO.fs_n200_dfpr_wo` (failures, E): not computed; printed −0.0811, second None; computed in the h285 part
- `TO.fs_n200_removed` (failures, E): not computed; printed 22, second None; computed in the h285 part
- `TO.fs_pooled_removed` (failures, E): not computed; printed 352, second None; computed in the h285 part
- `TO.tcv_n20000_auc_all` (failures, E): not computed; printed 0.8996, second None; computed in the h285 part
- `TO.tcv_n20000_auc_wo` (failures, E): not computed; printed 0.8966, second None; computed in the h285 part
- `TO.tcv_n20000_dfpr_all` (failures, E): not computed; printed 0.0258, second None; computed in the h285 part
- `TO.tcv_n20000_dfpr_wo` (failures, E): not computed; printed 0.0275, second None; computed in the h285 part
- `TO.tcv_n20000_edits` (failures, E): not computed; printed 2,172, second None; computed in the h285 part
- `TO.tcv_n20000_removed` (failures, E): not computed; printed 45, second None; computed in the h285 part
- `TO.tcv_n2000_removed` (failures, E): not computed; printed 1, second None; computed in the h285 part
- `TO.tcv_n200_removed` (failures, E): not computed; printed 1, second None; computed in the h285 part
- `TO.tcv_pooled_edits` (failures, E): not computed; printed 5,966, second None; computed in the h285 part
- `TO.tcv_pooled_removed` (failures, E): not computed; printed 47, second None; computed in the h285 part
