### Fixed

- **Gate Antigravity `PreInvocation` continuations across the injection hook and transcript logger ([#2189](https://github.com/robotrocketscience/aelfrice/issues/2189)).**

  `UserPromptSubmit` checks `session_ring.begin_prompt_turn` immediately after extracting `conversationId` and returns `{}` early without store reads, retrieval, sentiment feedback, command execution, `injection_events`, or `hook_audit.jsonl` writes when `invocationNum > 0` (or when absent or malformed `invocationNum` matches the active prompt key), while `PreCompact` and `SessionStart` (`source="compact"`) arm a one-shot `needs_reinject` flag in `session_ring` so post-compaction memory re-injection fires once mid-turn.

  The `aelf-transcript-logger` hook skips Antigravity `PreInvocation` events when `invocationNum > 0` and deduplicates omitted-`invocationNum` user turns beyond `DUP_WINDOW_SECONDS`.

  - On by default: yes (active whenever `--host antigravity` `PreInvocation` hooks run).
  - Reached from the hook path: yes (`aelfrice.hook.user_prompt_submit` -> `aelfrice.session_ring.begin_prompt_turn`, `pre_compact` / `session_start` -> `_reset_prompt_turn_state`, and `aelfrice.transcript_logger.main`).
  - Measured on: `tests/test_host_antigravity.py::test_antigravity_preinvocation_gates_continuations_and_compaction_reinject_2189` and `tests/test_host_antigravity.py::test_antigravity_transcript_logger_skips_preinvocation_continuations_2189` on `archon-ts`.
  - Precision: deterministic host `invocationNum` (`int >= 0`, excluding `bool`), `prompt_key`, and compaction `needs_reinject` state-machine gating (not a classifier).
