### Added

- **Session-unused retrieved beliefs fade on Stop while locked rules never fade ([#2040](https://github.com/robotrocketscience/aelfrice/issues/2040)).** Unlocked beliefs retrieved during a session that received no direct positive use feedback in that session previously kept their birth or accumulated posteriors forever, so a memory that stopped helping stayed ranked above one that kept helping. `aelf-stop-hook` now calls `feedback.fade_unused_session_beliefs`, which runs in one `BEGIN IMMEDIATE` transaction and adds a negative observation (`beta += max(0, 0.5 - neg_in_session)`) once per session to each active unlocked local belief injected during that session without direct positive use feedback after the session's `session_fade_watermarks` marker (excluding exposure-only, `retrieval_driven_feedback`, and `propagation:` rows). If Stop tentatively faded a belief on an earlier turn and direct positive feedback arrives on a later turn in the same session, Stop reverts the tentative fade and records a signed reversing row under `session_fade_reverted:<session_id>`. User-locked beliefs (`lock_level = 'user'`) never fade.

  To upgrade, you don't need to do anything.

  - On by default: yes. Set `AELFRICE_SESSION_FADE=0` (or `false`, `no`, `off`) to disable.
  - Hook path: Stop (`aelf-stop-hook` calls `feedback.fade_unused_session_beliefs`), paired with UserPromptSubmit (`aelf-hook` records `injection_events` and the session's `session_fade_watermarks` marker).
  - Measured on: two synthetic sessions in `tests/test_spec_intended_design.py::test_memories_that_stop_helping_fade_and_locked_rules_never_do` and `tests/test_session_fade_2040.py` (an unlocked belief used 3 times in session 1 and retrieved 3 times unused in session 2 drops below one used once in each session, while the locked rule keeps its rank and posterior).
  - Precision: not a labeling feature.
