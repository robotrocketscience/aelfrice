### Fixed

- **Keep `correction` beliefs verbatim in prompt-hook kind compression ([#2038](https://github.com/robotrocketscience/aelfrice/issues/2038)).** Moves `BELIEF_CORRECTION` from `LOOSER_BELIEF_KINDS` to `WHOLE_BELIEF_KINDS` in `compression.py` so multi-sentence bug-trap and postmortem corrections skip first-sentence truncation alongside `requirement`, `preference`, and user locks (unlocked beliefs remain subject to the existing 1,200-character renderer cap; user locks are uncapped). Only `factual` and `speculative` beliefs shrink to their first sentence plus ellipsis.
  - On by default: yes (`[user_prompt_submit_hook] kind_compression = true`).
  - Hook path: `UserPromptSubmit` hook (`aelf-hook`).
  - Measured on: read-only scan of a 3,772-active-belief store (truncated beliefs dropped from 349 to 59: 290 `correction` beliefs no longer first-sentence truncated, dropped characters fell from 543,015 to 56,055, leaving 59 `factual` beliefs truncated).
  - Precision: deterministic kind-set lookup (zero LLM calls, zero embeddings).
- **Suppress Stop-hook session fade during capture-only `used_memory_capture` runs ([#2040](https://github.com/robotrocketscience/aelfrice/issues/2040)).** When `[hook] used_memory_capture` or `AELFRICE_USED_MEMORY_CAPTURE` is enabled, `aelf-stop-hook` skips `fade_unused_session_beliefs` unless `AELFRICE_SESSION_FADE` is explicitly set to `1`/`true`/`yes`/`on`. Reuses the resolved `used_memory_capture` flag so Stop resolves capture config once without an extra `.aelfrice.toml` read for the fade gate. Default behavior with `used_memory_capture = false` is unchanged.
  - On by default: yes whenever `used_memory_capture` is enabled (`used_memory_capture` itself defaults to `false`).
  - Hook path: `Stop` hook (`aelf-stop-hook`).
  - Measured on: targeted subprocess Stop-hook tests (`tests/test_session_fade_2040.py`).
  - Precision: deterministic flag gate (zero LLM calls, zero embeddings).
