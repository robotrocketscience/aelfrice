### Fixed

- **The high-posterior arm of `aelf core` requires two posterior-moving feedback events ([#2006](https://github.com/robotrocketscience/aelfrice/issues/2006), [#2135](https://github.com/robotrocketscience/aelfrice/issues/2135)).** A belief qualifies on the high-posterior arm (posterior >= 2/3 and alpha+beta >= 4) only after at least two `feedback_history` rows with non-zero valence whose source is outside `store._NON_POSTERIOR_FEEDBACK_SOURCES` (excluding hook exposure rows and lifecycle-audit rows such as `user_retired`, `user_restored`, `user_deleted`, and `clamp_ghosts`), so ingest type priors and retire/restore pairs do not admit an unconfirmed belief into `aelf core`, the `SessionStart` `<core>` lane, or the core admission gate candidate set. The `--min-feedback-events` flag overrides the default threshold of `2` in `aelf core`.

  - On by default: yes. `CORE_MIN_POSTERIOR_FEEDBACK_EVENTS` (`2`) applies by default to `aelf core`, `SessionStart`, and `doctor` core-gate selection.
  - Hook path: SessionStart (`<core>` lane and trusted-memory selection) and Stop (session-end core-gate labeling).
  - Measured on: `tests/test_core_feedback_gate.py`, `tests/test_cli_core.py`, and 15 single-snippet mutants in `scripts/mutants_core_feedback.py`.
  - Precision: not a labeling feature.
