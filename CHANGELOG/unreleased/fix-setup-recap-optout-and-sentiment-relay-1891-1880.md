### Fixed

- **Persist `--no-sessionstart-recap` opt-out and unify relay stripping in sentiment feedback ([#1891](https://github.com/robotrocketscience/aelfrice/issues/1891), [#1880](https://github.com/robotrocketscience/aelfrice/issues/1880)).**

  Aelfrice persists `--no-sessionstart-recap` in `opt-out-hooks.json` so `SessionStart` omits the recap line in fresh processes and updates `detect_sentiment` to strip leading relay blocks through the shared `cut_relay` filter in `noise_filter` before classifying user reactions.

  - On by default: yes.
  - Reached from the hook path: yes (`SessionStart` recap check and `UserPromptSubmit` sentiment feedback).
  - Measured on: `tests/test_hook_sessionstart_recap.py`, `tests/test_sentiment_feedback.py`, `tests/test_hook_import_cost_1351.py`, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: not a new labeling rule; relay stripping reuses `noise_filter.cut_relay` and `noise_filter.starts_with_relay_prefix`.
