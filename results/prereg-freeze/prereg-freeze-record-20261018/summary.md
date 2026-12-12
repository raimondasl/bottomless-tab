# PREREG freeze record (prereg-freeze-record-20261018)

## In plain words

PREREG says its freeze commit writes down a set of fingerprints of the code: which prompt texts the loops use (template versions), which code decides scores and acceptance (science hashes) and which code the red-team checked (red-team hash), what the gates code and its settings are, and the four analysis files. This record computes every one of them from the code at `fa669f0` (`origin/main` after #104), by the code's own functions. The first M2 specs must pin these values; a difference later is a dated amendment. The gate settings are in `settings.json`, whose sha256 is `f38a0b632cf53c5f45cc843470bba8f2e24a86a43a4d69daeffb6b044f1dffa6`.

- Code commit: `fa669f026c5f17e903ceb2043462ace73833a013` (origin/main at fa669f0, the merge of PR #104 (m1/gates-notes at 818a06f): every pre-freeze gates/ change is in).
- Generated at `42b96cf985437c3c4f1bc4de07dfbc6ede999d65`; tracked tree clean: yes; no untracked code: yes; `fa669f0` an ancestor: yes.
- Byte-identical to the code commit (`git diff --quiet`): `harness` yes, `gates` yes, `bottomless` yes, `controls` yes, `analysis/inference.py` yes, `analysis/mixed_model.py` yes, `analysis/loop_summary.py` yes, `analysis/loop_replay.py` yes.
- Source of the list: PREREG.md on m1/prereg-draft at f3620ae (approved by the researcher on 2026-10-18): section 5.4 'The template version', section 7.2 'The rules freeze as implemented', section 8 'The analysis code freezes by hash'.

## Template versions (PREREG section 5.4)

| Machine and setting | Factor | Headroom | template_version | base_template_version | Constant | Draft's prefix matches |
|---|---:|---:|---|---|---|---|
| N100 without the headroom rule | - | - | `ca5ae7633a97ee364f65089c0c6d9d205e3fe05073621d9c5a78689fe7f519db` | (none) | `TEMPLATE_VERSION` | yes (`ca5ae763`) |
| N100 with the headroom rule at 0.8 | - | 0.8 | `d2c15dcf7448382e814b0aeba86c3bb11000d07c59ceec17b76e685f04e18108` | `ca5ae7633a97ee364f65089c0c6d9d205e3fe05073621d9c5a78689fe7f519db` | `HEADROOM_TEMPLATE_VERSION` | yes (`d2c15dcf`) |
| 285H at 0.292 without the headroom rule | 0.292 | - | `344ba8802b16554983227f8eb9858ab07f991639581a895a033605ec4744795c` | (none) | `SCALED_TEMPLATE_VERSION` | yes (`344ba880`) |
| 285H at 0.292 with the headroom rule at 0.8 | 0.292 | 0.8 | `66abc33ef6636d33ee61a1c5636815df4063f6544fd99f47a7953dc322120d34` | `344ba8802b16554983227f8eb9858ab07f991639581a895a033605ec4744795c` | `SCALED_HEADROOM_TEMPLATE_VERSION` | yes (`66abc33e`) |

- **0.292 against 0.303:** the 285H values at 0.292 equal those at 0.303 without the rule: yes; with it: yes. The factor's value is not hashed, as PREREG section 5.4 says, so the grid's 0.292 moves no template version.
- The named constants equal a fresh `template_version()`: yes.
- At the code commit the h285 machine profile's factor is 0.303; 0.292 comes with the M2 configs (notes, below).

## Science hashes and the red-team hash (PREREG section 5.4)

| Proposer kind | science_hash |
|---|---|
| `llm` | `943dfceb0553371be930941b3a6aa2367b893be851e3eab1dea2c57e9be02c55` |
| `c2` | `eb4de026d6911cda019f23b37eb6d6521f03512cbdfcff49844bc9fbeaa4d8dc` |
| `c3-random` | `8110c08644fe935499dd0fac9293cc42b342bf22bf3ca693867673c97c8ab577` |
| `c3-tpe` | `8110c08644fe935499dd0fac9293cc42b342bf22bf3ca693867673c97c8ab577` |
| `c5` | `036430fb62db481787a59af2fc80743fd7cc1e21f56fab27adcc3a590855df92` |

- **Red-team hash:** `eae5b62f7931b46a6bf399094c40d391679ec75c81f3bb5bef78937d0d1b03a8`.
- `c3-random` and `c3-tpe` read the same files (`controls/c3.py`, `bottomless/tuning.py`), so their science hashes are equal.
- For reference, not frozen by PREREG: infra hash `53fc8a14aa7f41f7c15b4dec71c296367629ee1a3389b42c40b0545a6e7a9793` (recorded per session, not in the spec), draw-cache hash `42555c09ce9e6f1dd8add86914c8aeb6ee501c93f3972acea88f7d0a019a6aa7`, and the test-only `scripted` kind's science hash `d8d38e90ad8c2fe077bacd930b2d3f7be54901255c4a0ef6101ea295e2955fce`.
- record.json holds the sha256 of every file these hashes read (61 files).

Committed red-team records at this red-team hash (descriptive; the paid-run gate also checks the attack set):

| Run | Machine | Passed | Real engine | Approved image | Clean tree |
|---|---|---|---|---|---|
| `redteam-20261014-h285` | h285 | True | True | True | True |
| `redteam-20261014-loops` | n100 | True | True | True | True |

## The gates (PREREG section 7.2)

- **Tree id of `gates/`** at the code commit (`git rev-parse fa669f026c5f17e903ceb2043462ace73833a013:gates`): `76ab565e087e3a975d4f54279626eb617a1a401f`; at the generating commit: `76ab565e087e3a975d4f54279626eb617a1a401f`.
- **Prompt version:** `f90abca04714c88ab1ce3438ed1395d3193c4b2481febb0d8f98dc71220fab82`, equal to `APPROVED_VERSION`: yes (approved 2026-10-13); the draft's `f90abca04714c88a…` matches: yes.
- **`gates.unfrozen`'s list** (the settings and defaults it prints): sha256 `8cbca2cc9321fbcfe26f6e27d6f77fa4d34cfcec25b7cd297b9c6a57421f8675`.

Each runner's recorded `code_sha256`:

| Runner | code_sha256 |
|---|---|
| `gates.evaluate` | one sha256 per `gates/*.py` (below) |
| `gates.replay (fresh-seed and train-cv)` | `079e7d75997e65c83df452e1616ed1130799700dabb8e810dc04b795fbe88d6f` |
| `gates.occam` | `c8dc2f37e8ee95b39459c5ac282215cdf04c57b2f3f59d0e040e597d79b5c740` |
| `gates.judge` | `bcbcf5aa96ad7f637e1fd78c7b078d429226cdea586b17fd9131ca921f33b92f` |

| gates/ file | sha256 |
|---|---|
| `gates/__init__.py` | `7fbf8c99987e45801be417111cf8892fb1b32d5cacca92e765eb073f4f5c9668` |
| `gates/common.py` | `62322080318e36f90a465f8d763d0ae699add615dc395910671cc382ea66106e` |
| `gates/evaluate.py` | `fa248ae44d23abd615bf6f452a8b15cd66e0c19351fb3735b90e549855da912e` |
| `gates/judge.py` | `4490b04a5d6861be2c07cd59830533baa3019ffbfff9aaef7849450d86c32501` |
| `gates/occam.py` | `261a7bf2dd685ae3b27532867cd690dac9fd65cdc95ee63781f6f3ad2265c918` |
| `gates/paid.py` | `a457fc959cc212483af505e6558b30141f5f2c747736284d8209dcf6e53f1771` |
| `gates/prereg.py` | `ecfe0612f924495e0f377eb33e1a7157156b0113a3a70449ddb67a2950fb4ed7` |
| `gates/prompts.py` | `81d4712d8d878dd35b03d9e3999ae8f615e9fde953f9211e4c091b27ad6f4f84` |
| `gates/replay.py` | `996a6d3c1bafb5fdc7bda33a0ce5bd2781bd3b7b8c31d7e8ad77d62304deddf0` |
| `gates/scores.py` | `cec64d91f1e3446f7c943d98325cfe7c95bc3d5054ce02fc7673c2dff24ab544` |
| `gates/unfrozen.py` | `28377cb6bae88c873d0ea6b46092be2659dadfd414415bad19858ea846098e54` |

## The gate settings (PREREG section 7.2)

`settings.json` (canonical JSON: sorted keys, separators ',' and ':', UTF-8, one trailing LF) holds one object per command and seed namespace. **Its sha256: `f38a0b632cf53c5f45cc843470bba8f2e24a86a43a4d69daeffb6b044f1dffa6`.**

| Command | What is recorded | settings_sha256 (as the runner records it) |
|---|---|---|
| `gates.evaluate --seed-namespace scm` | settings (B = 2000; with --primary B = 20000), gate_settings, seed string `20261016/bootstrap/scm/joint` | (the evaluator records the settings, not a hash) |
| `gates.evaluate --seed-namespace real` | settings (B = 2000; with --primary B = 20000), gate_settings, seed string `20261016/bootstrap/real/joint` | (the evaluator records the settings, not a hash) |
| `gates.replay run --gate fresh-seed` | settings | `7309372a6baa5af124d0eb4e4b325b6011e61dc8d9f99a267845af8611239749` |
| `gates.replay run --gate train-cv` | settings | `bed6a2980650530143ad1e3f84c4b5f033fc01419ed25df27e7689b08666e638` |
| `gates.occam run` | settings; describer `gpt-6-luna` (openai, flex, effort medium, max_tokens 16000); reproducer `gpt-6-luna` (openai, flex, effort medium, max_tokens 16000) | `0b9e75b3205855b7bb6837ce642c532ecf4984615e6b9fe160dfd833a597c809` |
| `gates.judge run` | settings; model `claude-haiku-5-5` (anthropic, default, effort medium, max_tokens 8000) | `4b6c7f6747b67c476c8a2f73baf2fed72818c63f0ddcb430bebd6d182d1e836c` |

Every replay, Occam and judge settings object reads back through its command's `settings_from_json` to the same settings: yes.

## The analysis files (PREREG section 8)

Commit `fa669f026c5f17e903ceb2043462ace73833a013`.

| File | sha256 |
|---|---|
| `analysis/inference.py` | `a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40` |
| `analysis/mixed_model.py` | `0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b` |
| `analysis/loop_summary.py` | `7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac` |
| `analysis/loop_replay.py` | `844640cd49417795a9720d3e3ccd1e87d55a73156a117e7cd3b89440c7d7ccb0` |

## Gaps

- gates.occam run and gates.judge run require a --settings file, and no committed settings file for the confirmatory Occam or judge runs exists at fa669f0. Recorded: the settings their code builds from an empty object (settings_from_json({})), which are the dataclass defaults, with the models the code pins (gates.paid.LUNA as describer and reproducer, gates.paid.HAIKU as judge: the researcher's choices of 2026-10-13, judge max_tokens of 2026-10-15). A confirmatory run's settings file must give these settings: its meta.json's settings_sha256 must equal the one recorded here.

## Notes

- gates.replay run takes an optional --settings file; none is committed, so the recorded settings are the defaults it uses without one (settings_from_json(gate, None)). This is the command's own default, not a gap in the values, but no file pins it.
- The grid's factor 0.292 is not in the code at fa669f0: harness.machines' h285 profile still holds 0.303, and the M2 configs at 0.292 come in their own PR (PREREG section 5.4, a [CODE] marker). The 285H template versions are computed at 0.292 by spec_template_version and are equal at 0.303, so that PR moves no template version unless it changes a template text (harness/prompt.py, the feedback texts in harness/rules.py, or the package versions in harness/sandbox-requirements.txt that the package line names).

## What this record does not show

- That the code is correct: it records what the code is, not whether it does what PREREG says.
- PREREG.md's own version string: the sha256 of the frozen file is recorded at registration and in `results/decisions.md` (PREREG section 12), since a file cannot hold its own hash.
- That any M2 spec pins these values: the first M2 specs must, and any difference is a dated amendment.
- The M2 configs at 0.292, their limits or their prompt figures (their own PR).
