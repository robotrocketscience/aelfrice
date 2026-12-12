### Fixed

- **Harden onboard slash staleness, concurrent sessions, split pair labels, speculative rehash, and `PoolItem` visibility ([#2065](https://github.com/robotrocketscience/aelfrice/issues/2065)).**

  Aelfrice detects stale pre-#2064 `/aelf:onboard` slash/skill files in `doctor`, `upgrade-cmd`, and `SessionStart`, serializes `start_onboard_session` under `BEGIN IMMEDIATE`, copies `onboard_pair_labels` in `store split`, filters onboarding `RELATES_TO` edges in `_maybe_rehash_speculative_v2`, and exports `PoolItem` publicly ([#2065](https://github.com/robotrocketscience/aelfrice/issues/2065)).

  - On by default: yes.
  - Hook path: yes (`SessionStart` notice on stale pre-#2064 `/aelf:onboard` files).
  - Measured on: `tests/test_onboard_typing_followups_2065.py`, onboard/split/slash suites, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: not a labeling feature.
