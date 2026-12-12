# Sheet `loops`: the shared loop reader (first-stage program)

For the independent re-derivation recorded in `results/decisions.md:12042-12130`. A blind writer implements
`analysis/rederive/loops.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field names,
paths, settings and file pins.

## 1. What it re-derives

From the raw loop records of every run, the program writes one line for each started loop. Each line holds the
per-loop quantities the groups' estimators read:
- the loop's identity and settings, and its join keys;
- whether it is done or truncated, and the K it reached;
- index 0's V and T, and σ0;
- the reads at the nested K's: the incumbent, V_K, T_K, the validation and true gains, E1 and E2 in nats, in SU and in
  accuracy SU, E3 against the host R_ref, and the counts of accepted, falsely accepted and unresolved edits;
- the failure and quality counts, the cost, token and CPU totals, the timing medians and the sandbox check;
- the reference pair it joins.

The lines are compared field by field with every committed per-loop file (section 5.3) before any group uses them.
After that the groups read this program's views in place of the committed `loops.jsonl` files.

## 2. Where it runs

**Official runs: split by where the records are.**
- *The 285H* runs every M2-M4 run of the run table (section 3.2) and the 285H trial runs. It holds the loop records
  of all of them. The N100 holds only the main grid's and part of `m3-real-greedy`'s, and without their ledgers
  (`ledger.jsonl`), which the cost and token fields need. This follows the plan's table, where `loop-aggregates`,
  `estimands` and `sonnet` are 285H groups.
- *The N100* runs the October pilot runs: `dryrun-20261006`, `shakedown-20261006`, `pilot-luna-20261009`,
  `pilot-luna-20261010`, `pilot-controls-20261010` and `pilot-c2-20261014`. They ran on the N100, and their raw records
  are there. Whether the 285H has copies is not known (open point 1).

**What the N100 holds for trying the program** (`ls results/raw/loops/`):
- *Run folders with loop records* (`<run>/loops/<loop_id>/`): `dryrun-20261006`, `m2-f1-grid`, `m3-real-greedy`,
  `pilot-c2-20261014`, `pilot-controls-20261010`, `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`,
  `pilot-luna-20261010`, `shakedown-20261006`.
- *A run-level `ledger.jsonl`* is present in `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`,
  `pilot-luna-20261010` and `shakedown-20261006`. It is absent here for `m2-f1-grid` and `m3-real-greedy` (their
  ledgers are on the 285H), for `dryrun-20261006` (a scripted proposer, no paid call) and for the control runs
  `pilot-controls-20261010` and `pilot-c2-20261014`.
- *A loop folder holds* `spec.json`, `loop.json`, `proposals.jsonl` and `attempts/a<4 digits>/`.
  - A pilot loop folder also holds `incumbent-a<4 digits>.npz` and `tmp/`, plus `sandbox_check.json` in control
    loops.
  - In `m2-f1-grid` and `m3-real-greedy` the loop folders hold only those four entries, and the attempt folders hold
    `train.py` only, with no arrays.
- *The pilot loops with full attempts and `arrays.npz`* are in `pilot-luna-20261010`, `pilot-controls-20261010`,
  `pilot-c2-20261014`, `dryrun-20261006` and `shakedown-20261006`. This unit reads no arrays. They serve only as
  complete-format examples, and their ledgers (where present) exercise the cost path.
- *Not inputs:* `diag-*`, `m2-strategy-tag*` and `m3-strategy-audit*` hold only ledgers of other work, and `draws/`
  holds starter caches.

**What a try on the N100 can check:**
- the six October pilot runs in full, against their committed files;
- `m2-f1-grid` and the `m3-real-greedy` loops present, with every field except the ledger fields of section 4.14.

## 3. Inputs and formats

### 3.1 Roots (command-line options with defaults)

- `--raw-root`, default `results/raw/loops`: `<raw-root>/<run>/loops/<loop_id>/...` and `<raw-root>/<run>/ledger.jsonl`.
- `--committed-root`, default `results/loops`: `<committed-root>/<run>/{partition.json, meta.json, sessions.jsonl}`.
- `--ref-root`, default `results/ref-hpo`: every `<ref-root>/<ref run>/pairs-*.jsonl`.

### 3.2 The run table and the views

The program reads the runs below, in this order; `--runs` may name a subset. A run whose raw folder
`<raw-root>/<run>/loops/` is missing is skipped and listed in `meta.json` with the reason. A **view** is the set of
done lines of the listed runs, written in run order and, within a run, in loop order (section 4.2). It reproduces
one committed `loops.jsonl` file line for line, in the same order. The order matters downstream: bootstrap units and
clusters are taken in order of first appearance (`docs/g3-interface.md:223-228`).

| View | Runs, in order | Committed target | Target sha256 |
|---|---|---|---|
| `f1-controls` | `m2-f1-grid`, `m2-controls`, `m2-controls-c3r-2k-20k`, `m2-c5-mixes` | `results/m4-estimands/m4-estimands-20261129/f1-controls/loops.jsonl` | `e74e5b9a38bf76bd57d977d8d83e72634903d7e7903588ffc14b1eaad1c14307` |
| `f0f3` | `m2-f0f3`, `m2-f0f3-d89`, `m2-c5-f0f3` | `results/m4-estimands/m4-estimands-20261129/f0f3/loops.jsonl` | `d883a9637bd381d4e7a7a953df711fef8ec66d8c08bfe456e93d6888dbb5b6df` |
| `k300` | `m2-k300` | `results/m4-estimands/m4-estimands-20261129/k300/loops.jsonl` | `2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4` |
| `d2` | `m2-d2` | `results/m4-estimands/m4-estimands-20261129/d2/loops.jsonl` | `3a25a8ef6805c754da6a7173b7457ce49474cc979622da71cc77af918236a881` |
| `glm` | `m3-second-proposer` | `results/m4-estimands/m4-estimands-20261129/glm/loops.jsonl` | `6b92d6b7609fc12e387683c6e2b14d6171a5fa9308cbe6bc46b73949a2624c27` |
| `online` | `m3-online-confirmation` | `results/m4-estimands/m4-estimands-20261129/online/loops.jsonl` | `a1279105ac2802891e4fcdcfe6d37508de3f0f8b27ae774514f31fa92e5f3818` |
| `real` | `m3-real-greedy`, `m3-real-online` | `results/m4-estimands/m4-estimands-20261129/real/loops.jsonl` | `09ba3940e7aa1124bdb0d250fb1de95d6738343ec08653a1aa74ab3f3a30a32f` |
| `m2-f1-grid` | `m2-f1-grid` | `results/loops/m2-f1-grid/loops.jsonl` | `11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a` |
| `sonnet-joint` | `m4-sonnet-pilot-20261130`, `m4-sonnet-opt2-20261130` | `results/loops/joint-m4-sonnet-pilot-20261130+m4-sonnet-opt2-20261130/loops.jsonl` | `6b2fe86eb84b5bddbf0ca9cd337bd7a36572c5b87a7fe4584c9bcc987b25f501` |
| `h285-trial-glm-20261015` | that run | `results/loops/h285-trial-glm-20261015/loops.jsonl` | `38aec5d14a71eb1ba19010fa1c6cb93b142d29dbfd9578d0946e8adf7d72d162` |
| `h285-trial-luna-20261015` | that run | `results/loops/h285-trial-luna-20261015/loops.jsonl` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` (empty file) |
| `h285-trial-luna12-20261015` | that run | `results/loops/h285-trial-luna12-20261015/loops.jsonl` | `2999f56f6ab33cb36299209430040900a7e5c3674a2a8af2f47b37d269803b79` |
| `h285-trial-luna24-20261016` | that run | `results/loops/h285-trial-luna24-20261016/loops.jsonl` | `f24eb7c7f704f1195214e08587618fb14fe81d4fe078f5c60fad92e4b92346dc` |
| `h285-trial-sol-20261015` | that run | `results/loops/h285-trial-sol-20261015/loops.jsonl` | `c7282dc8fa9d572293a613fd39ef14be6c3e8a38420674d157350fcafb21e250` |
| `dryrun-20261006` | that run | `results/loops/dryrun-20261006/loops.jsonl` | `6c5cdbd6240dae8c554311f0cab8d940acc2fb2a05421c02016e4439d949b73b` |
| `shakedown-20261006` | that run | `results/loops/shakedown-20261006/loops.jsonl` | `9ac72fd40a12f98a72cd82f713a51d449b56de2c2a03f311f7059491dbf87f3e` |
| `pilot-luna-20261009` | that run | `results/loops/pilot-luna-20261009/loops.jsonl` | `9027f7b50022081d000ad2e52e8578e9030335a8f08a8d9a3db438f3ef5e36f5` |
| `pilot-luna-20261010` | that run | `results/loops/pilot-luna-20261010/loops.jsonl` | `3f33b0fe647a059d14b1fcf70acebc4837567e62cc4c6fb2a2634454207670a9` |
| `pilot-controls-20261010` | that run | `results/loops/pilot-controls-20261010/loops.jsonl` | `96acc1e045c5acae5bb9d7bebf09d5f2cbe40e35525b0c4f2fb07f258e34c3f1` |
| `pilot-c2-20261014` | that run | `results/loops/pilot-c2-20261014/loops.jsonl` | `f1391033209849ff473909e6f5218c8b52b6b869228e5fb32d26c1175ec88414` |

The default run order of `loops.jsonl` (all started loops) is:
1. `m2-f1-grid`, `m2-controls`, `m2-controls-c3r-2k-20k`, `m2-c5-mixes`;
2. `m2-f0f3`, `m2-f0f3-d89`, `m2-c5-f0f3`, `m2-k300`, `m2-d2`;
3. `m3-second-proposer`, `m3-online-confirmation`, `m3-real-greedy`, `m3-real-online`;
4. `m4-sonnet-pilot-20261130`, `m4-sonnet-opt2-20261130`;
5. the five `h285-trial-*` runs in the table's order;
6. the six October pilot runs in the table's order.

Further committed per-loop files are compared by key, not as views:
- `results/loops/sens-listed8-pilot-luna-20261010/loops.jsonl` (`ac08f28cf9a1b9cf19fe718e21cf833c273e1a817cba3614c6d05d9e8e61c602`)
  and `results/loops/sens-rule6-pilot-luna-20261010/loops.jsonl`
  (`17d02d51e490420e94450344abe4dd0733af629eba8b8ee8774f1769f44386ce`). They are sensitivity readings of
  `pilot-luna-20261010` with some loops left out. Each of their lines is compared with the program's
  `pilot-luna-20261010` line of the same loop; their extra field `sensitivity` is not compared.
- `results/m4-sonnet-cells/m4-sonnet-cells-20261130/filter/balanced-{sonnet,luna,glm}.jsonl`. `balanced-sonnet` and
  `balanced-glm` have the same sha256 as the `sonnet-joint` and `glm` targets. `balanced-luna`
  (`47222a48da68a09802a46d50e9f319fefabb4644d0d1f1f3d11b037f407f3117`) is a subset of the `m2-f1-grid` lines. That filter
  is the `sonnet` group's, so no view is written for it.
- The `"loops"` array of each loop summary holds **every started loop, done or not**, in the same line format. These
  are the files `results/m4-estimands/m4-estimands-20261129/<view>/summary.json` and
  `results/loops/<run or joint>/summary.json`, used to check the not-done lines (section 5.3).

### 3.3 Committed run records (per run, under the committed root)

These files are written by the runner, not by the summary, so the program may read them. Read only the keys named here.
`meta.json`'s `final` block also holds run totals, which the writer should not look at.
- `partition.json`: `loops`, the ordered list of the run's configured loop ids.
- `meta.json`:
  - `start.git_commit`, `start.git_dirty_tracked`, `start.git_untracked_code` and `start.evaluator`;
  - `final.sessions[]`, each with `started_utc`, `ended_utc`, `git_commit`, `git_dirty_tracked`, `git_untracked_code`
    and `infra_hash`.
- `sessions.jsonl`: one JSON object per line. Only `type` is used, to count the lines whose `type` is `"start"`.

### 3.4 Raw records (per loop, under `<raw-root>/<run>/loops/<loop_id>/`)

- **`spec.json`**: the loop's `LoopSpec` as JSON (`harness/config.py:225-237`, `:298-348`, `:392-406`). A null
  optional field is left out of the file.
  - *Fields used:* `experiment`, `namespace`, `instance_id`, `card_hash`, `draw` (int), `n_val` (int), `arm`,
    `disclosure`, `K` (int, the loop's own budget), `failures_count_toward_K` (bool), `max_attempts`,
    `truncated_K_rule`, `full_scoring`, `machine` and `machine_time_factor` (absent on the N100),
    `accept_predict_headroom` (absent when the loop had no headroom rule), `history_window`, `accept_precision`,
    `feedback_digits`, `template_version`, `prereg_version`, `image_id`, `host_packages`, `limits`, `science_hash`,
    `prefix_rows`, `shadow_R`.
  - *The `proposer` object:* `label`, `kind`, `eval_mode`, `provider`, `model`, `reasoning_effort`, `tier`,
    `max_tokens`, `params`.
  - The loop id is `<namespace>-<instance_id>-d<draw>-n<n_val>-<arm>-<disclosure>-K<K>-<proposer label>`
    (`harness/config.py:350-353`). It must equal the folder name; refuse the run otherwise.
- **`loop.json`** (`harness/loop.py:407-426`): `done` (true for exit `done` or `truncated`), `truncated`,
  `exit_reason`, `K_reached`, `sigma0_ll`, `sigma0_err`, `tier_mismatches` and `sandbox_check` (an object whose
  `status` is used). The file is missing in a loop that never ended a session.
- **`proposals.jsonl`**: one record per committed attempt, the commit point (design `docs/m1-harness-design.md:536-551`;
  `harness/records.py:441-468`). Index 0 is the starting incumbent: kind `starter`, or `c2-base` for C2. Fields used:
  - *identity:* `a` (attempt index), `t`, `k` (the counting index after this attempt), `proposer_kind`,
    `parent_attempt`, `incumbent_after`, `created_utc`, `committed_utc`;
  - *outcome:* `status` (`valid`/`failed`), `failure_stage`, `failure_kind`, `failed_at`, `truncated_reply`;
  - *scores:* `V_ll`, `V_err`, `T_ll`, `T_err`, `T_rows`, `dT_full`;
  - *decision:* `accepted`, `would_accept`, `accept_blocked`;
  - *labels:* `label`, `label_status`, `near_delta`, `delta_binding`;
  - *execution:* `purity_sampled`, `purity_checked`, `evaluations_discarded`, `stage_reached`;
  - *code and model:* `proposal_sha256`, `model_returned`;
  - *costs:* `cpu_seconds`, `llm_cost_usd`;
  - *timing:* `train_seconds`, `predict_seconds`, `host_fit_seconds`, `host_predict_us_per_row`, `host_score_seconds`,
    `slot_wait_seconds`, `api_seconds`.

  Records written before a field existed lack it. Read an absent key as null (`docs/m1-harness-design.md:442`).
- **`sandbox_check.json`** (control loops only): `status`, `agree`, `within_time_rule`, `n_checked`, `max_abs_diff`,
  `pred_max_diff`.
- **`<raw-root>/<run>/ledger.jsonl`** (run level; design `docs/m1-harness-design.md:714`; `harness/budget.py:572-635`).
  One record per call, with `type` `call`, `call_unknown` or `call_failed`. Lines of any other `type` (the run header,
  batch records) are ignored. Fields used: `call_id`, `loop_id`, `type`, `input_tokens`, `cached_input_tokens`,
  `output_tokens`, `reasoning_tokens`, `cost_usd_list`, `cost_usd` (the spend the call adds: the larger of list and
  provider cost), `model_returned`, `tier_mismatch`, `seconds`. A missing ledger means no calls (control and scripted
  runs have none).

### 3.5 Reference pairs

These are the files `<ref-root>/<ref run>/pairs-*.jsonl`. Today only `ref-hpo-20261004` exists, with
`pairs-main-w{0,1,2}.jsonl` and `pairs-pilot-w{0,1,2}.jsonl`. One pair per line. Fields used: `namespace`,
`instance_id`, `draw`, `card_hash`, `status`, `R_ref` (host), `R_ref_se`, `R_ref_sandbox`, `ref_matches_host`,
`ref_entry`, `T_start`, `T_start_se`, `headroom`, `n_private`. The namespace `real` has no pairs.

### 3.6 How records link

- A loop is (run id, loop id), and that pair is the key of every output line and of every comparison.
- Ledger calls link to a loop by `loop_id` within the run's own ledger.
- A loop links to its reference pairs by (`namespace`, `instance_id`, `draw`) and then by `card_hash` (section 4.10).
- A loop links to its run's committed records by the run id.

### 3.7 Pins

The program checks each file below and records the result in `meta.json`. A mismatch does not stop the run. That
run's lines are marked unverified, and the mismatch is printed as a count.
- **Committed run records** (current hashes, computed when this sheet was written).
  `results/m4-selection/m4-selection-20261129/meta.json` recorded the same values for `m2-f1-grid`, `m2-controls`,
  `m2-f0f3`, `m2-f0f3-d89`, `m2-k300`, `m2-d2`, `m3-second-proposer` and `m3-online-confirmation`.

  | Run | partition.json | meta.json | sessions.jsonl |
  |---|---|---|---|
  | `m2-f1-grid` | `55e270f6bcf01fd59cb9495c912e693c560de5c94bebc91d4d2344df55bd6b79` | `5d608700b5c0160fc5d43aab172c5fbddde5a9eb42f8fbf9056e5bc39bd41037` | `4ba1f1efbbe3d1645e0fb2a899480f67716509b1f3e24bcffa9496c6d71f755d` |
  | `m2-controls` | `e0a1e947e5c43a2de820571a31876ee15dd66fdee6b4723522deddee2896276f` | `9a30a6c8f64a99e4c7e5e98c20a95903f189a738883759c49852336a4f135af8` | `9b31b6eff060bbada1275fc686ded390e788ad45236c62bb873951f3983dd33d` |
  | `m2-controls-c3r-2k-20k` | `9d715d92a5fb6b0b3249babb3bfa623d8f20a94b0da8053953d4d7e4a39a888f` | `24ebc552deafa5239ec861105050e182ff4c27ad06e26b09127ab80cac6cdbbf` | `8febe86aeb747596b43fd58071e7738c714e48c5e3ced86abb5768f27ea23191` |
  | `m2-c5-mixes` | `a3ef2de7a00a5fe442311e9211e8c2c024a42e0b36b3c48011cdfea93f9d4b77` | `87c75c4497194fae0371fe588b73ace411d8f91427e473401de7ff1c7c4780ab` | `178e139ed15bd2d17ee76645fb5f12144b61b847c5d8a433e669cdaea41de055` |
  | `m2-f0f3` | `252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23` | `2cf7ff063c25a815e4ef804953d55978fa43f1cf6c435b52521e6ed83383a147` | `a86734df09593cb790631a4fda3604f2e4314e733a2321ba8bbfe49a648bb8f0` |
  | `m2-f0f3-d89` | `65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c` | `dc2ea84a7ef11665f7bc164d41d51cac234f217468e05adbb07bd22af64b8257` | `33978307830cdbecf0bd4df103b48a38a65aac48ee52eb422aab191839f9b965` |
  | `m2-c5-f0f3` | `9ac8a69dc9628af130f7b4602ea0f130c57699ce2da2969c07a587fcadc84184` | `60236491732bb249c8621233b3f256a6e62218de745b1098aebdc6fea0ce10b8` | `1f5908dbb6b3b7caf156f348fafc6c02246b1054dd94ee8d61d28997b9e1d6ba` |
  | `m2-k300` | `fc989c3e6ef43a659eded58afe9bb0752c3a78da873a3c5687e2b859aa211f73` | `03a53eced60a81d04357b43b1ca131b59ff936cb2fa7af4c57acc83e70cf8683` | `040d33270550c28da35842d8af414f17ae8ac0fd4f73c85b95e5293aa8fc87a5` |
  | `m2-d2` | `d57f8656912ad38770816e5acc2fa84bb8605cf6bc47ba45b652a79dc3b5c0c8` | `e7d3970572b85617780a007d20cb4e2e6096fb2ba1349c3499ce6dd80ac7ee24` | `7dd5c2320dda04e88e5c382dc2cfa794d4c381742c0ffcbdb151bac096d33705` |
  | `m3-second-proposer` | `84d3fa578443ee7b6cc900e281ee866e01923ef3a8d38824a2e25ba1e112f5f3` | `8fa6cc3990e6ea2af8a423479182c0467a0dc4aafee4c87d61a10d086216f923` | `fcf621131e48d842aadecd8827908b3b9fa21306e4ec778386f446a981d435e6` |
  | `m3-online-confirmation` | `66f7434e945aad7d2f48f06f88755edafa4f33765ef858025371fe480e7dadc1` | `7f3e8e909512e8d16e6787bb8b0e520e9d4e5d9100eff18413405b602676dbe5` | `929c684d05361ad8aa984632a396b75c4db8e9bc77a1708b1c156694f9ac6032` |
  | `m3-real-greedy` | `49349b10750af44fcca9c2837e0d1416f4ce7d1176a6ccd5f333c1dff1a927cf` | `d24a48415547fe6513cb43a4860838547795ea659296310abde5a0726f47dcf7` | `250b16c3a7616bcecb27c10007bf0471bdeb0e34e59eaa33da3356d5ab6544db` |
  | `m3-real-online` | `340ad168fff8932853363117e550f7c03288e88d774f703af3f8245a3d54e12e` | `cd0fd41802ed52c9c77655ca89459a1319053c5b783432da016f5db6baa6d98f` | `d1e87d5b257b2f0b6db31a18ad54e0d2edb52b921a79e32d19abdc58ee80a177` |
  | `m4-sonnet-pilot-20261130` | `6fecd870b6775b2e5d895a88b01dc1edf3fd9d748237d15c341393ce0f006bd1` | `ea787d953f07eccaa06eb88e2f37b128159b373e4986975d3f3cf502f200e852` | `32e8c7fbc9620926197889493a4aa4563ef38faae51c76209c7b2957ae9dde0e` |
  | `m4-sonnet-opt2-20261130` | `514ffbb40757932d214748fef1a5cd8fe46d1793fca37093744d87be7583916f` | `9ae92bc778b226c8b85b16fc94c3c44f01a9f78d6073df1ce4288dbae0d31853` | `d5c85770ca784dade62a42f142b40aa8442f7877f781039a18ed75df343a0341` |

- **Raw ledgers.** The pins below were recorded by the meta.json files of `m4-selection-20261129` and
  `m4-selection-real-20261129`. No pin is recorded for the control runs (which may have no ledger), the Sonnet runs or
  the pilot and trial runs. For those, the program records the hash it read.

  | Ledger | sha256 |
  |---|---|
  | `m2-f1-grid/ledger.jsonl` | `e94fd05d6b6f1cc4fd021c9a20c9d545b386d8e337ac9d1f9522836e5d2a4bb1` |
  | `m2-f0f3/ledger.jsonl` | `646b5f2466184f21f4e618cec56b2b92996a6af0ceb7581332754e25969da4e6` |
  | `m2-f0f3-d89/ledger.jsonl` | `aeb517d03217c75d6a3479147851402999607f4208d91cfe68278f420ea583c4` |
  | `m2-k300/ledger.jsonl` | `092b8d43e253253874ba153e8910ca2a46311489d885d620719967c27dfcf8ae` |
  | `m2-d2/ledger.jsonl` | `88d5638bec88f910e639a3b648b19673d89ecbfcd9e9621632d179cf65309feb` |
  | `m3-second-proposer/ledger.jsonl` | `68b2fecee30c9687d918723b6657f8467bcdd88f9e940780d2db1fb58ee4e6fb` |
  | `m3-online-confirmation/ledger.jsonl` | `7684553aa42b9b6c53e9e8bb4139540f878d3363c3e0f528fd2b8c9c65b37a77` |
  | `m3-real-greedy/ledger.jsonl` | `ba26c0cfe6c6b8c0a00eda48333332d02b3c6943c0a76d6deb6e0164ffe69ea8` |
  | `m3-real-online/ledger.jsonl` | `5c7b103b21d1d19d17861edce86d1b2bc6c54f6e3593f22fc60cc3b8f959be31` |

- **Reference pairs** (current hashes):

  | File | sha256 |
  |---|---|
  | `ref-hpo-20261004/pairs-main-w0.jsonl` | `ef2ca8f3947feb245d08fe7137af4a90e60e1240924cc76946d300caaa977302` |
  | `ref-hpo-20261004/pairs-main-w1.jsonl` | `c4a3f540092e360c0934d5598f75464fae9726fbf4ff5f87329fd68ed42db94d` |
  | `ref-hpo-20261004/pairs-main-w2.jsonl` | `9bb95a7ab3427ec8b59595de949401cf18515499e683f0dac728f8b1f9b1fb86` |
  | `ref-hpo-20261004/pairs-pilot-w0.jsonl` | `4300d4e94b7c4639377c7f331a49d1276052427990c9ce42ee4eedac6e9d12ab` |
  | `ref-hpo-20261004/pairs-pilot-w1.jsonl` | `3122236c7c081c36c530adfdbdfc1155eff17d98af989ab1ba71d07dbed4a1cb` |
  | `ref-hpo-20261004/pairs-pilot-w2.jsonl` | `0fc16009f9e61bdfd8d56ca9ddd3f6bb4172e81720dca8de0132009b76ce1bbe` |

## 4. Definitions

Approved texts, cited throughout:
- `PREREG.md` sections 4.1-4.2 (`:203-251`), 5.3 (`:338-362`), 6.1 (`:688-721`) and 9.1-9.5 (`:1161-1213`);
- the design doc `docs/m1-harness-design.md`: §2.6 (`:135-150`, the descriptive defaults as built, which
  PREREG.md:712-720 adopts), §3.4 (`:344-359`), §4.5-4.6 (`:401-443`), §5.3 (`:491-499`), §5.5 (`:521-527`), §5.7
  (`:536-551`), §5.9 (`:585-607`) and §7.3 (`:712-718`);
- the G3 recipe in words, `docs/g3-interface.md:205-221`;
- decisions `results/decisions.md:787-822` (the criterion-3 rule and K2's "within 1%" reading).

Choices that only the original's code settles are marked **[from the original's code]**.

### 4.1 Reading files

- A JSONL file is read as its complete lines in order. A last line without a final newline is a torn write and is
  ignored. A damaged complete line stops the run (`harness/records.py:308-323`).
- A missing or unreadable `loop.json` or `sandbox_check.json` reads as absent. A missing `ledger.jsonl` reads as no
  calls.
- `proposals.jsonl` records are sorted by `a`. They run 0, 1, 2, ... with no gaps (`harness/loop.py:428-430`), so "the
  record of attempt j" is the j-th record.

### 4.2 Which loops, and in what order

- **The run's loop list** is `partition.json`'s `loops`, in its order. If that file or list is absent, use the sorted
  names of the folders under `<raw-root>/<run>/loops/` **[from the original's code]**.
- **A loop is started** when its `spec.json` reads; a listed loop without one is *not started* (section 4.17).
- **Line order.** Every started loop gets one line in `loops.jsonl`. Lines follow the run order (section 3.2), then
  the run's loop list order. Views keep the same order.
- **done** is true when `loop.json` exists and says `done`, and the loop has at least one record
  **[from the original's code, the second condition]**.
- Only done loops enter the views (`PREREG.md:1207`; design `:139`: "Only loops whose loop.json says done enter the
  estimands; the others are listed as pending"). A done loop includes a truncated one (`PREREG.md:1207`).

### 4.3 Identity and settings (copied)

Each line copies:
- from the spec: `experiment`, `namespace`, `instance_id`, `card_hash`, `draw`, `n_val`, `arm`, `disclosure` and `K`;
- from the spec's proposer object: `label` (output `proposer_label`), `kind` (`proposer_kind`), `eval_mode`, `model`
  (`model_requested`), `provider`, `reasoning_effort`, `tier`, `max_tokens` and `params` (`proposer_params`). Each is
  null when the spec lacks it.

Further settings:
- `counting` is `"a"` when `failures_count_toward_K` is true, else `"t"` (`PREREG.md:233-237`).
- `truncated_K_rule`, `max_attempts` and `full_scoring` are copied.
- `machine` is the spec's `machine`, or `"n100"` when the spec has none: a spec without machine fields ran on the
  reference machine, the N100 (`harness/machines.py:50`; `PREREG.md:248`).
- `machine_time_factor` is the spec's value, or null.
- `history_window`, `accept_precision`, `feedback_digits`, `template_version`, `prereg_version`, `image_id`,
  `host_packages`, `limits`, `science_hash`, `prefix_rows`, `shadow_R` and `accept_predict_headroom` are copied as
  stored, null when absent. These are CLAUDE.md's per-loop meta fields, and design `:149` says loops.jsonl carries
  them.

### 4.4 Join keys (design §5.9, `docs/m1-harness-design.md:607`; PREREG.md:713)

- **experiment_key** is the loop's `spec.json` with the fields `harness/config.py:155-159` excludes left out.
  `harness/config.py:451-481` computes it, and the writer may import `harness.config` (`LoopSpec.from_json`,
  `experiment_key`, `experiment_key_id`): the key is the record library's own definition, not an analysis choice.
- `experiment_key_id` is the sha256 hex of the key's canonical JSON: sorted keys, separators `,` and `:`, ASCII
  escaping.
- **cell**: the key without its `proposer` entry. **variant**: the key's `proposer` entry. **setting**: the cell
  without `instance_id`, `draw` and `n_val`.
- `cell_id`, `variant_id` and `setting_id` are the first twelve hex characters of the sha256 of the same canonical
  JSON of the cell, the variant and the setting **[from the original's code: the canonical form and the truncation]**.

### 4.5 Git state, raw path and record times (copied bookkeeping)

- `git_commit`, `git_dirty_tracked` and `git_untracked_code` come from the run's `meta.json` `start` block.
- **sessions_git** lists the git states of the run's sessions that overlap the loop's records
  **[from the original's code]**:
  - the loop's span runs from the `created_utc` of record 1 (of record 0 when the loop has only record 0) to the
    `committed_utc` of its last record;
  - go through `final.sessions` in order, and skip a session only when the span's two ends, its `started_utc` and its
    `ended_utc` are all present and either `ended_utc` < span start or `started_utc` > span end (comparing the
    ISO-8601 strings as text);
  - each kept session gives `{git_commit, git_dirty_tracked, git_untracked_code}`, and repeats are dropped, keeping
    first occurrences in order.
- **raw_path** is the loop folder's path relative to the repository root, with forward slashes. A path outside the
  repository is written absolute, with the home folder replaced by `~` (`harness/runner.py:251-257`).
- **first_utc** is record 0's `created_utc`, and **last_utc** is the last record's `committed_utc`; both are null with
  no records.

### 4.6 Index 0, σ0 and standard-error units

- **V_0** is record 0's `V_ll`. Index 0 is the starter, or for C2 its own base model; every gain starts there
  (`PREREG.md:694`, `:711`; design `:142`).
- **T_0** is record 0's `T_ll`. Index 0 is always full-set scored. T_0 is taken from the record, not from
  `loop.json`'s copy **[from the original's code]**.
- **index0_kind** is record 0's `proposer_kind`.
- **sigma0_ll** and **sigma0_err** come from `loop.json`: the oracle's σ0 of the draw's starter, for log-loss and for
  error (`PREREG.md:207`, `:216-220`; design `:496-498`).
- **su** = sigma0_ll / √n_val, and **su_err** = sigma0_err / √n_val. Each is undefined (null) when its σ0 is null or 0
  (`PREREG.md:207`, `:220`; `docs/g3-interface.md:218`).
- Dividing anything by an undefined or zero su gives null.

### 4.7 T on the full private set (`PREREG.md:715`; design `:141`; `docs/g3-interface.md:215-217`)

M is record 0's `T_rows`, the full private row count. Go through the records in order of `a`, skipping any record whose
`V_ll` is null. Each remaining record j gets a full-set pair (T_ll, T_err):
- `T_rows` equals M: its own (`T_ll`, `T_err`);
- else, if it is accepted, its `dT_full` is not null and its parent's full-set T_ll is known: T_ll = the parent's
  full-set T_ll − `dT_full`, with T_err unknown (no full-set error difference is logged);
- else both are unknown.

A record skipped for a null `V_ll` has no full-set T. These rules are **[from the original's code]** where they go
beyond `PREREG.md:715`.

### 4.8 The reads at K (`PREREG.md:714`, `:1198-1201`; design `:140`, `:589`; `docs/g3-interface.md:212-214`)

- **The read points** are ten, thirty, one hundred and three hundred, each kept when it does not exceed the loop's K,
  plus K itself, in ascending order. Reads are made only for done loops; a not-done loop's line has an empty `reads`
  list **[from the original's code]**.
- **The read at K** uses the records sorted by `a`, with `reached` = the last record's `k`:
  - *K ≤ reached:* the incumbent is the `incumbent_after` of the last record with `k` ≤ K. K_read = K, truncated =
    false.
  - *K > reached and `loop.json`'s `exit_reason` is `"truncated"`:* the loop stopped at `max_attempts` below K, and the
    spec's `truncated_K_rule` decides. `carry_forward` gives the final record's `incumbent_after` with K_read = K;
    `read_at_t_max` gives the same incumbent with K_read = reached; `exclude` gives incumbent null and K_read null.
    Truncated = true in all three.
  - *K > reached otherwise:* the loop has no read at K, and that read is left out of the line.
- Each record's `k` already follows the spec's counting (`harness/rules.py:375-400` states the same rule; write your
  own code from these words, and do not import it).

### 4.9 Per-read quantities (`PREREG.md:694-703`; design `:141-143`)

Each read entry holds `K` (the read point), `K_read`, `truncated` and `incumbent` (the incumbent's attempt index). When
the incumbent is not null:
- **V_K** is the incumbent record's `V_ll`. **T_K** and its error **T_K_err** are the incumbent's full-set pair
  (section 4.7); T_K_err is used, not written.
- **vgain** = V_0 − V_K. **vgain_SU** = vgain / su.
- When T_K is known (E1 and E2 are absent otherwise):
  - **E2** = T_0 − T_K (true gain), and **E1** = vgain − (T_0 − T_K) (optimism);
  - **E1_SU** = E1 / su, and **E2_SU** = E2 / su;
  - when the loop's reference pair is "ok" (section 4.10), also:
    - **ref_denominator** = T_0 − R_ref, with the host R_ref (`PREREG.md:242-245`);
    - **E3** = (T_0 − T_K) / (T_0 − R_ref), null when the denominator is 0;
    - **within_ref_headroom** = (T_K − R_ref ≤ one per cent × (T_0 − R_ref)), K2's reading (`PREREG.md:247`;
      decisions `:815-819`);
    - **within_ref_rel** = (T_K ≤ R_ref × (1 + one per cent)), reported but not used by K2 (decisions `:819`).
- When both record 0's full-set T_err and T_K_err are known (accuracy, `PREREG.md:218`, `:721`):
  - verr = record 0's `V_err` − the incumbent's `V_err`;
  - **E1_err_SU** = (verr − (T0_err − T_K_err)) / su_err, and **E2_err_SU** = (T0_err − T_K_err) / su_err.
- The accepted-edit counts of section 4.11.

The line-level **E1_SU_final** and **E2_SU_final** are E1_SU and E2_SU of the read whose K equals the loop's own K;
null when that read or value is missing.

### 4.10 The reference pair (E3's join; `PREREG.md:241-246`, `:716`; design `:142`, `:590`)

Read every pair line of every `pairs-*.jsonl` under the reference root, files in sorted path order and lines in file
order. Tag each pair with its source, `<ref run folder>/<file name>`. For a loop:
1. Take the pairs with the loop's (`namespace`, `instance_id`, `draw`) whose `status` is not `"pending"`. None:
   status **"pending"**.
2. Keep those whose `card_hash` equals the spec's `card_hash`. None: **"card mismatch"**, with `source` the first
   found pair's source.
3. If the kept pairs carry more than one distinct (`R_ref`, `T_start`) pair of values: **"ambiguous"**, with
   `sources` listing every kept pair's source.
4. Take the first kept pair. If its `R_ref` is null: **"no reference"**, with `source` and `why` (the pair's
   `status`).
5. Else **"ok"**, with `source` and the pair's `R_ref`, `R_ref_se`, `R_ref_sandbox`, `ref_matches_host`, `ref_entry`,
   `T_start`, `T_start_se`, `headroom` and `n_private`.

Steps 1-5, and the fields each status carries, are **[from the original's code]**; the statuses themselves are design
`:142`. A pending pair is never imputed.

**T_0_minus_T_start** = T_0 − T_start when index 0 is the starter (`index0_kind` `"starter"`), the status is "ok" and
T_start is not null; else null (design `:142`, `:499`).

### 4.11 Accepted-edit counts per read (E4's inputs; `PREREG.md:701`, `:354-355`; design `:589-591`)

**The records made by the read:** those with `k` ≤ K when K ≤ reached; every record when K > reached
**[from the original's code]**. Among them, the accepted attempts are those with `a` > 0 and `accepted` true. The
counts use the labels as logged: a prefix label for a prefix-scored proposal (definition 10, `PREREG.md:348-357`).
- **n_accepted**: the number of accepted attempts.
- **n_accepted_false**: accepted attempts whose `label` is exactly false.
- **n_accepted_unresolved**: accepted attempts whose `label_status` is `"unresolved"`.

An accepted attempt with a null label counts in n_accepted only **[from the original's code]**. Acceptance is read
from the logged `accepted` flags and `incumbent_after` path. It is never re-derived, so a proposal the headroom rule
blocked is never an incumbent (design `:442`).

### 4.12 Quality counts (P(ΔT > δ) inputs; `PREREG.md:225-228`, `:1187`, `:1211`; decisions `:792`)

- **n_attempts**: the number of records minus one (every attempt after index 0).
- **n_valid**: attempts with `a` > 0 and `status` `"valid"`.
- **n_labelled**: valid attempts whose `label` is not null and whose `label_status` is not `"unresolved"`.
- **n_improving**: labelled attempts whose label is true.

### 4.13 Failure counts (`PREREG.md:1179-1196`; design §3.4 `:344-359`, `:149`, §4.6 `:440-442`)

Over the attempts with `a` > 0 (the *tried* attempts):
- **attempts**: all tried attempts. **valid**: those with status `valid`. **failed**: those with status `failed`.
- **kinds**: a count per failed attempt keyed `"<failure_stage>/<failure_kind>"`, with `"/completion"` appended when
  `failed_at` is set (only `"completion"` is possible) **[from the original's code: the key format]**.
- **timeouts**: failed attempts whose `failure_kind` ends with `_timeout`.
- **impure**: failed attempts whose kind is `impure`. **completion_failures**: failed attempts with `failed_at`
  `"completion"`.
- **replies**: tried attempts whose `truncated_reply` is not null, or whose `failure_stage` is `"reply"`.
- **cut_replies**: replies whose `truncated_reply` is true, or whose `failure_kind` is `"truncated"` (cut replies over
  every reply, A15; `PREREG.md:1184`).
- **cut_replies_valid**: cut replies with status valid.
- **cut_replies_failed_kinds**: a count per failed cut reply, keyed `"<failure_stage>/<failure_kind>"` with no
  completion suffix.
- **near_delta**: valid attempts whose `near_delta` is true. **near_delta_of**: valid attempts whose `near_delta` is not
  null (`PREREG.md:229`).
- **delta_binding_se**: valid attempts whose `delta_binding` is `"se"`. **delta_binding_of**: valid attempts whose
  `delta_binding` is not null (`PREREG.md:224`).
- **purity_sampled**: tried attempts whose `purity_sampled` is true, the V-independent sample.
  **purity_sampled_impure**: of those, the ones whose `failure_kind` is `impure` (design `:149`).
- **label_unresolved**: valid attempts whose `label_status` is `"unresolved"` (`PREREG.md:1192`, `:1211`).
- **purity_checked**: tried attempts whose `purity_checked` is true.
- **evaluations_discarded**: the sum over tried attempts of `evaluations_discarded`, with null as 0.
- **rerun_after_scoring**: tried attempts whose `stage_reached` is `"scored"` (design §5.7 `:544`, B3)
  **[from the original's code: the count's definition]**.
- **null_edits**: valid attempts with a parent whose own `proposal_sha256` equals the parent attempt's record's
  `proposal_sha256`, both not null (design `:146`) **[from the original's code]**.
- **headroom_blocked**: valid attempts with `accept_blocked` set. **headroom_blocked_would_accept**: of those, the
  ones with `would_accept` true (design `:440`, `:442`).

The whole block is null for a loop with no records.

### 4.14 Calls, tokens and cost from the ledger (design §7.3 `:714`)

1. Read the run's ledger, keeping lines whose `type` is `call`, `call_unknown` or `call_failed`. Drop any later line
   whose `call_id` was already seen, so the ledger is idempotent by call id and the first occurrence is kept.
2. Take the kept calls whose `loop_id` is the loop's id. Of these, the *answered* calls are those of type `call`.
3. Compute:
   - **n_calls**: all the loop's calls;
   - **calls_by_type**: the count per type;
   - **input_tokens**, **cached_input_tokens**, **output_tokens** and **reasoning_tokens**: integer sums over the
     answered calls, with null as 0 **[from the original's code: answered calls only]**;
   - **cost_usd_list**: the sum of `cost_usd_list` over all the loop's calls;
   - **cost_usd_billed_est**: the sum of `cost_usd` over all the loop's calls;
   - **tier_mismatches**: answered calls with `tier_mismatch` true;
   - **models_returned**: the sorted distinct non-empty `model_returned` of the answered calls, united with those of
     the loop's records;
   - **call_seconds_median**: the median of `seconds` over the answered calls where it is not null; null if there are
     none.
4. From the records and `loop.json`:
   - **records_llm_cost_usd**: the sum of the records' `llm_cost_usd`, null as 0, over all records;
   - **tier_mismatches_loop**: `loop.json`'s `tier_mismatches`.

On the N100, `m2-f1-grid` and `m3-real-greedy` have no ledger. All ledger fields except the record part of
`models_returned` are then not comparable (section 5.3).

### 4.15 CPU and timing (design `:589-598`, `:715`)

- **cpu_seconds**: the sum of `cpu_seconds` over all records, index 0 included, null as 0.
- **cpu_core_hours**: cpu_seconds divided by the number of seconds in an hour.
- **timing_median**: for each of `train_seconds`, `predict_seconds`, `host_fit_seconds`, `host_predict_us_per_row`,
  `host_score_seconds`, `slot_wait_seconds` and `api_seconds`, the median over the attempts with `a` > 0 whose value
  is not null, or null if there are none.
- All medians are the middle value, or the mean of the two middle values for an even count.

### 4.16 Sandbox check (controls only; design `:149`)

- **Agent loops** (proposer kind `llm` or `scripted`): null.
- **A control loop that is not done:** `{"status": "loop not done"}`.
- **A done control loop:** an object with these fields:
  - `file_status`: `sandbox_check.json`'s `status`, or null without the file;
  - `loop_json_status`: `loop.json`'s `sandbox_check.status`, or null;
  - `status`: `"pending"` when the file is missing or unreadable, or when its status is neither `"complete"` nor
    `"skipped"` (a check a later session would run again), else the file's status;
  - `agree`, `within_time_rule`, `n_checked`, `max_abs_diff` and `pred_max_diff`, from the file;
  - `copies_differ`: true when the file is present and non-empty and `loop_json_status` differs from `file_status`.

The pending rule and `copies_differ` are **[from the original's code]**.

### 4.17 Run-level fields (`runs.jsonl`; design `:139`; `PREREG.md:1207`)

One line per run read:
- **run_id**.
- **evaluator** and **git_commit**: from `meta.json`'s `start` block.
- **sessions**: the number of `sessions.jsonl` lines whose `type` is `"start"`.
- **infra_hashes**: the sorted distinct non-empty `infra_hash` values of `meta.json`'s `final.sessions`.
- **loops_in_config**: the length of `partition.json`'s `loops`, or null without it.
- **loops_started**: the number of loops with a readable spec.
- **loops_done**: the number of done loops.
- **loops_pending**: the ids of the started loops that are not done, in loop order.
- **not_started**: the ids in the loop list without a `spec.json`, in loop order.

These counts are bookkeeping that the `loop-aggregates` group reads. That group may use this file, or derive the
counts again.

### 4.18 Writing values

- Numbers are written unrounded, as JSON numbers at full double precision. A non-finite float is written as null.
- Where the original omits a key, writing it as null is equivalent; the comparison treats absent and null alike.
  The original omits:
  - E1, E2 and the reference fields when their conditions fail;
  - the accuracy forms when an error is unknown;
  - the counts when the incumbent is null;
  - in `ref`, every field its status does not carry;
  - every field after `failures` for a loop with no records.

## 5. Output fields

All fields are class **E**: compared on unrounded values, exactly for integers, booleans, strings and null, and for
floats within 1e-9 × max(1, |target|) (the plan's E rule, applied to unrounded values). There are no tokens and no
printed formats, so the "format" column gives the JSON type.

### 5.1 `loops.jsonl` and the views: one object per loop

| Field | Meaning | How computed | Format | Class | Notes |
|---|---|---|---|---|---|
| `run_id` | run | the run folder name | string | E | key |
| `loop_id` | loop | the spec's id (= folder) | string | E | key |
| `experiment` | costs.csv experiment label | 4.3 | string | E | copy |
| `namespace`, `instance_id`, `card_hash` | where the loop ran | 4.3 | string | E | copy |
| `draw`, `n_val`, `K` | draw, validation size, own budget | 4.3 | int | E | copy |
| `arm`, `disclosure` | arm and disclosure | 4.3 | string | E | copy |
| `proposer_label`, `proposer_kind`, `eval_mode` | proposer | 4.3 | string | E | copy |
| `model_requested`, `provider`, `reasoning_effort`, `tier` | LLM settings | 4.3 | string or null | E | copy |
| `max_tokens` | LLM setting | 4.3 | int or null | E | copy |
| `proposer_params` | control parameters | 4.3 | object or null | E | copy |
| `counting` | `a` or `t` | 4.3 | string | E | |
| `truncated_K_rule`, `full_scoring`, `accept_precision` | settings | 4.3 | string | E | copy |
| `max_attempts`, `feedback_digits`, `prefix_rows`, `shadow_R` | settings | 4.3 | int | E | copy |
| `machine` | machine profile | 4.3 | string | E | `n100` when absent |
| `machine_time_factor`, `accept_predict_headroom` | settings | 4.3 | number or null | E | copy |
| `history_window`, `host_packages`, `limits` | settings | 4.3 | object | E | copy |
| `template_version`, `prereg_version`, `image_id`, `science_hash` | pins | 4.3 | string or null | E | copy |
| `git_commit`, `git_dirty_tracked`, `git_untracked_code` | the run's start git state | 4.5 | string, bool | E | bookkeeping |
| `sessions_git` | git states of overlapping sessions | 4.5 | list of objects | E | bookkeeping, compared in order |
| `experiment_key_id` | full key hash | 4.4 | string | E | |
| `cell_id`, `variant_id`, `setting_id` | join ids | 4.4 | string | E | |
| `raw_path` | loop folder | 4.5 | string | E | bookkeeping (open point 4) |
| `done`, `truncated` | loop state | 4.2, `loop.json` | bool | E | `truncated` is false without loop.json |
| `exit_reason` | exit code | `loop.json` | string or null | E | |
| `K_reached` | counting index reached | `loop.json` | int or null | E | |
| `first_utc`, `last_utc` | record times | 4.5 | string or null | E | |
| `cpu_seconds`, `cpu_core_hours` | CPU | 4.15 | number | E | |
| `records_llm_cost_usd` | records' LLM cost | 4.14 | number | E | |
| `tier_mismatches_loop` | loop.json count | 4.14 | int or null | E | |
| `sandbox_check` (and its fields) | control check | 4.16 | object or null | E | |
| `n_calls`, `calls_by_type` | ledger calls | 4.14 | int; map | E | ledger, 285H |
| `input_tokens`, `cached_input_tokens`, `output_tokens`, `reasoning_tokens` | tokens of answered calls | 4.14 | int | E | ledger, 285H |
| `cost_usd_list`, `cost_usd_billed_est` | spend | 4.14 | number | E | ledger, 285H |
| `models_returned` | returned model strings | 4.14 | sorted list | E | |
| `tier_mismatches` | ledger count | 4.14 | int | E | ledger, 285H |
| `failures.*` (every field of 4.13) | failure counts | 4.13 | int; maps for `kinds` and `cut_replies_failed_kinds` | E | maps compared as key-value sets |
| `timing_median.*` (the seven keys of 4.15) | medians | 4.15 | number or null | E | |
| `call_seconds_median` | call latency median | 4.14 | number or null | E | ledger, 285H |
| `sigma0_ll`, `sigma0_err` | σ0 | 4.6 | number or null | E | |
| `V_0`, `T_0` | index 0 | 4.6 | number | E | |
| `index0_kind` | starter or c2-base | 4.6 | string | E | |
| `ref.status` and the fields its status carries | reference pair | 4.10 | object | E | |
| `T_0_minus_T_start` | starter check | 4.10 | number or null | E | |
| `E1_SU_final`, `E2_SU_final` | final read in SU | 4.9 | number or null | E | |
| `reads[].K`, `.K_read`, `.truncated`, `.incumbent` | the read | 4.8 | int, bool | E | reads matched by `K` |
| `reads[].V_K`, `.T_K`, `.vgain`, `.vgain_SU` | gains | 4.9 | number or null | E | |
| `reads[].E1`, `.E2`, `.E1_SU`, `.E2_SU` | E1, E2 | 4.9 | number | E | absent when T_K is unknown |
| `reads[].E3`, `.ref_denominator`, `.within_ref_rel`, `.within_ref_headroom` | E3 and K2 inputs | 4.9 | number, bool | E | only with an "ok" pair |
| `reads[].E1_err_SU`, `.E2_err_SU` | accuracy forms | 4.9 | number | E | |
| `reads[].n_accepted`, `.n_accepted_false`, `.n_accepted_unresolved` | E4 inputs | 4.11 | int | E | |
| `quality.n_valid`, `.n_attempts`, `.n_labelled`, `.n_improving` | P(ΔT > δ) inputs | 4.12 | int | E | |

**Fields not covered, and why:**
- `sensitivity`, only in the two `sens-*` files: a property of that reading (which loops were left out), not of the
  loop.
- The original's per-attempt and per-edit lists: `timing` (per-attempt seconds), `call_seconds` and
  `call_input_tokens` (per call), `calibration` (per valid edit), `quality.segments` (incumbent segments) and
  `reads[].auc_pairs`. The original strips them from every committed per-loop file (design `:148`: "The committed
  summary.json keeps per-loop rows without per-edit lists"), so they cannot be compared. No token in
  `docs/rederive/tokens/*.json` reads them through a committed per-loop file. The calibration tokens come from the
  replay's tailoring summary, and E5 comes from the gate evaluator. A group that needs one asks the main session to
  extend this sheet.
- Fields of gated arms' `loop.json` (`online_gate`) and of the records' gate fields are not on the committed lines. The
  `gated` group reads them itself.

### 5.2 `runs.jsonl`: one object per run

| Field | Meaning | How computed | Format | Class | Notes |
|---|---|---|---|---|---|
| `run_id` | run | | string | E | key |
| `evaluator`, `git_commit` | start block | 4.17 | string or null | E | copy |
| `sessions` | sessions started | 4.17 | int | E | |
| `infra_hashes` | distinct infra hashes | 4.17 | sorted list | E | |
| `loops_in_config`, `loops_started`, `loops_done` | counts | 4.17 | int or null | E | |
| `loops_pending`, `not_started` | loop ids | 4.17 | list | E | compared in order |

The comparison target is the `runs.<run_id>` entry of the same summary.json files (section 3.2), fields of the same
names. The science-hash flags there are not covered.

### 5.3 The comparison (run before any group uses the output)

The comparison is a separate step owned by the main session; the blind writer's program never opens the targets.
1. **Coverage.** For each view, the target's lines and the view's lines must hold the same set of (run_id, loop_id)
   keys, each once, **in the same order**.
2. **Lines.** Each line's covered fields (section 5.1) are compared by the E rule. Nested objects are compared field
   by field. `reads` entries are matched by `K`. Lists are compared in order, except `models_returned` and
   `infra_hashes`, which are sorted. A field absent in the target is reported as "not in target", not as a miss:
   older files were written by earlier versions of the original. The original's commit for each target is its
   summary.json `git.commit`.
3. **Not-done lines.** The not-done lines of `loops.jsonl` are compared with the summaries' `"loops"` arrays by key,
   in the same way.
4. **Sensitivity files.** Each `sens-*` line is compared with the `pilot-luna-20261010` line of the same loop,
   ignoring `sensitivity`.
5. **N100 limits.** On the N100 the ledger fields (marked "ledger, 285H" in section 5.1) of `m2-f1-grid` and
   `m3-real-greedy` are listed as not compared.
6. **Reports.** One line per (target, key, field) that differs, with both values, written to the comparison's own
   output and never back into this program's folder.

A field that differs is investigated as the plan's "A miss" paragraph says (`results/decisions.md:12115-12120`), before
any group uses that field.

## 6. Resampling and seeds

None. The unit computes per-loop and per-run quantities only, with no bootstrap, no simulation and no random draw;
`docs/g3-interface.md` section 6 does not apply. The only thing downstream resampling needs from this unit is the
**line order** of each view (section 3.2), which must equal the target file's.

## 7. Not redone

The program starts from the stored outputs of these steps:
- **The loops themselves.** The LLM calls, sandbox and host fits and predictions, and the oracle scoring on private
  rows are not redone. They produced each record's `V_ll`, `V_err`, `T_ll`, `T_err`, `T_rows`, `dT_full`, `label`,
  `label_status`, `near_delta`, `delta_binding` and `would_accept`, and the logged `accepted` and `incumbent_after`
  path. The stored file is `proposals.jsonl`.
- **σ0.** It comes from the oracle on the draw's starter cache. Stored file: `loop.json` (`sigma0_ll`, `sigma0_err`).
- **Paid-call accounting.** Prices, usage and served tiers are as the runner recorded them. Stored file:
  `ledger.jsonl`.
- **The reference tuning.** The TPE search, the host and sandbox refits, `R_ref_sandbox` and T_start come from the
  ref-hpo run. Stored files: `results/ref-hpo/ref-hpo-20261004/pairs-*.jsonl`.
- **The controls' end-of-loop sandbox checks** (container refits). Stored file: `sandbox_check.json`.
- **The sessions' git states.** Stored files: committed `meta.json` and `sessions.jsonl`.

## 8. The program's contract

- **Module:** `analysis/rederive/loops.py`.
- **Command:**
  `uv run python -m analysis.rederive.loops --out DIR [--raw-root results/raw/loops] [--committed-root results/loops]
  [--ref-root results/ref-hpo] [--runs RUN ...]`.
  `--out` is required. The run refuses if DIR already holds any output named below.
- **Outputs:**
  - `DIR/loops.jsonl`: one line per started loop of every run read, done or not, in the order of section 4.2. Each
    line is one JSON object with the fields of section 5.1, followed by an LF.
  - `DIR/runs.jsonl`: one line per run read (section 5.2).
  - `DIR/views/<view>.jsonl`: one file per view of section 3.2 whose runs were all read. Each holds the done lines of
    `loops.jsonl` for the view's runs, in order. A view with a run missing is not written and is listed in `meta.json`.
  - There is no `values.json`: the unit has no tokens, and it is checked by the field comparison of section 5.3.
  - `DIR/meta.json`:
    - `unit: "loops"`;
    - the git commit and dirty flag;
    - the start and end UTC, and the CPU seconds;
    - the command;
    - the runs read, and the runs skipped with reasons;
    - per run: the loops started, done and not started (counts), and whether its ledger was present;
    - `inputs`: every file read, with its path and sha256. This covers every `spec.json`, `loop.json`,
      `proposals.jsonl`, `sandbox_check.json`, ledger, committed run record and pair file;
    - the pin check of section 3.7, per pinned file: expected, found, match;
    - each output file's sha256.
- **Console:** it prints only counts, paths and sha256s, never a value from a record or an output line.
- **Single-threaded.** It reads raw records only through code. It opens no committed `loops.jsonl`, summary or replay
  file.
- **Libraries.** It may use `harness.config` for the experiment key (section 4.4), plus numpy and the standard library.
  It does not import `harness.rules.read_at_K` (section 4.8).

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing scripts:**
  - `analysis/loop_summary.py`, and what it imports from `analysis/` (`analysis/contention_rules.py`);
  - `controls/sandbox_check.py` (all of `controls/` is off limits);
  - the scripts that consume or filter its lines: `analysis/inference.py`, `analysis/m4_estimands.py` and
    `analysis/m4_sonnet_cells.py`, together with every other file under `analysis/` except `analysis/rederive/`;
  - `gates/`, `anchor/` and `real/`.
- **Tests:** all of `tests/` (for example `tests/test_loop_summary.py`). `tests/reference_replay.py` is not used by
  this unit.
- **The target result folders:**
  - in `results/loops/<run>/`, every file except `partition.json`, `meta.json` and `sessions.jsonl` (the program's
    inputs; the program reads only the keys of section 3.3). So `loops.jsonl`, `summary.json`, `summary.md`,
    `replay*` and `results/loops/joint-*/` are closed, as is every `sens-*` folder;
  - `results/m4-estimands/`;
  - `results/m4-sonnet-cells/`;
  - every other group's result folder, `results/m4-selection/` included.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/` and `drafts/`.

## 10. Open points (for the main session)

1. **Official machine.** Two facts were not settled from the texts:
   - whether the 285H holds every run's loop records and ledgers, including the main grid's and `m3-real-greedy`'s
     ledgers (`m4-selection-20261129`'s meta lists `results/raw/loops/m2-f1-grid/ledger.jsonl`, so the machine that
     ran it had it);
   - whether the October pilot runs exist only on the N100.

   The split in section 2 assumes yes to both.
2. **Older targets.**
   - The pilot, trial and `m2-f1-grid` targets were written by earlier commits of the original (their summary.json
     `git.commit`). Fields added later are absent there, and a field whose definition changed between commits would
     differ. Such a difference is a version question, not a token miss; the main session decides how to record it.
   - The M4 targets (`m4-estimands-20261129/*`) were all written at one commit. The Sonnet joint file was written at
     another.
3. **The `sens-*` files** come from `pilot-luna-20261010` with loops left out. They are compared by key (section 5.3).
   That assumes a loop's line does not depend on which other loops were read. In the original that holds: rows are
   per loop, and the reference pairs are read globally.
4. **Bookkeeping fields.** `raw_path`, the git fields and `sessions_git` depend on where the repository and the raw
   root are. If the 285H's raw root lies outside its repository, `raw_path` differs by design. Record that as a note;
   it is no reason to change a definition.
5. **Pins.**
   - Ledger pins are recorded only for the runs of section 3.7, and the controls runs may have no ledger file at all.
   - Per-loop raw-file pins (`spec.json`, `loop.json`, `proposals.jsonl`) for the M2-M3 runs are recorded in
     `results/m4-selection/m4-selection-20261129/meta.json` and `.../m4-selection-real-20261129/meta.json`. The writer
     may not open those folders. The main session may hand them to the program as a pin file if it wants that check.
6. **`runs.jsonl`** goes beyond the per-loop brief. It is included because `loop-aggregates` prints run-level counts:
   - sessions and infra hashes from `runs[m2-f1-grid]`;
   - the not-started and not-done totals, and the configured loops, through `m4-sensitivity`.

   If that group's sheet computes them itself, this file is only a cross-check.
7. **Lists not covered** (section 5.1): per-attempt timings, per-call seconds, calibration edits, incumbent segments
   and AUC pairs. If a group sheet turns out to need one (for example criterion 3's block bootstrap, or the ops
   table's call-latency distribution), this sheet must be extended. Those lists have no committed per-loop
   counterpart to compare against.
8. **The comparison step's program** (section 5.3) is not named by the plan. It could be part of
   `analysis/rederive/compare.py` or a companion; the main session decides.
